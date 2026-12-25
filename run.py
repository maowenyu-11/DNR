import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from model import CleanDenoiser, Generator, labels_for, known_bce
from metrics import candidate_labels, full_candidate_metrics

ROOT = Path(__file__).resolve().parent
DATASETS = ('ml-1m', 'kuaireal', 'book')
FULL_METHODS = ('DNR-G', 'DNR-B', 'DNR-BL')
METHODS = tuple(method for full in FULL_METHODS for method in
                (full, full + '-noadv', full + '-nokl', full + '-heuristic'))
SEEDS = (999, 1000, 1001, 1002, 1003)

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()

def is_dnr(method):
    return method in METHODS

def make_model(args, method):
    return CleanDenoiser(args).to(args.device)

def args_for(dataset, device):
    receipt = json.loads((ROOT / 'dataset.json').read_text())[dataset]
    s = receipt['statistics']
    args = SimpleNamespace(dataset=dataset, item_num=s['item_num'], user_num=s['user_num'], max_len=s['his_len'], hidden_dims=128, data_latent_dim=128, stage1_choose=50, transformer_n_head=4, transformer_n_layer=2, dropout=.5 if dataset=='book' else .3, is_user=False, is_feedback=True, lambda_nosise=.1, lambda_his=.1, lambda_m=.2, lambda_n=.1, device=str(device), weight_decay=0. if dataset=='book' else .001, decay_step=160, batch_size=512, epochs=160, warmup_epochs={'ml-1m':40,'kuaireal':80,'book':100}[dataset], patience=20)
    args.lambda_noise = {'ml-1m':.4,'kuaireal':.3,'book':.5}[dataset]
    args.lambda_nosise = args.lambda_noise
    args.lambda_m = {'ml-1m':.4,'kuaireal':.6,'book':.4}[dataset]
    args.lambda_rank = 0.
    args.lambda_kl = .1
    args.generator_switch = 0
    return args, receipt

def predict(model, method, batch, ids, scores):
    return model.forward_eval(batch, scores, ids)

@torch.inference_mode()
def evaluate_model(model, method, data, cache, device):
    model.eval()
    predictions = []
    for ix, batch in batch_iterator(data, 256, device):
        ids, scores = candidate_batch(cache, ix, device)
        output = predict(model, method, batch, ids, scores)
        assert output.shape == ids.shape and torch.isfinite(output).all()
        predictions.append(output.cpu().numpy())
    labels, _ = candidate_labels(cache['ids'], data['slate'], data['slate_y'], data['known'])
    return full_candidate_metrics(labels, np.concatenate(predictions))

def list_loss(logits, y, known):
    masked = logits.masked_fill(~known, -1000000000.0)
    target = y * known
    count = target.sum(1)
    valid = count > 0
    if not valid.any():
        return logits.sum() * 0
    target = target / count.clamp_min(1)[:, None]
    return -(target[valid] * F.log_softmax(masked[valid], 1)).sum(1).mean()
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def arrays(file):
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def batch_iterator(data, size, device, shuffle=False, seed=0):
    n = len(data['user'])
    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    chunks = [order[i:i + size] for i in range(0, n, size)]
    if shuffle and len(chunks) > 1 and (len(chunks[-1]) == 1):
        chunks[-2] = np.r_[chunks[-2], chunks[-1]]
        chunks.pop()
    for ix in chunks:
        batch = [torch.as_tensor(data[k][ix], device=device, dtype=torch.float32 if k in ('his_y', 'slate_y') else torch.bool if k == 'known' else torch.long) for k in ('user', 'his', 'his_y', 'slate', 'slate_y', 'known')]
        yield (ix, batch)

def candidate_batch(cache, ix, device):
    return (torch.as_tensor(cache['ids'][ix], device=device), torch.as_tensor(cache['scores'][ix], device=device))

def configure_numerics():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)

def dnr_flags(method):
    if method not in METHODS:
        raise ValueError(method)
    return {'adversarial': not method.endswith('-noadv'), 'regularization': not method.endswith('-nokl'), 'heuristic_only': method.endswith('-heuristic'), 'noise': 'B' if method.startswith('DNR-B') else 'G'}

def noise_objective(generator, model, batch, ids, scores, base, adv_weight, kl_weight):
    from model import frozen_denoiser, perturb
    y, known = labels_for(batch, ids)
    target = y
    with frozen_denoiser(model):
        with torch.no_grad():
            can, user = model(batch, ids)
        residual = generator.bn1(generator.fc1(can.detach() + user.detach()[:, None])).squeeze(-1)
        z = perturb(target, base + 0.1 * F.normalize(residual, dim=1))
        prediction = model.forward_denoise(can.detach(), user.detach(), z)
        p = scores.detach().clamp_min(1e-07)
        p = p / p.sum(1, keepdim=True)
        q = z.clamp_min(1e-07)
        q = q / q.sum(1, keepdim=True)
        return kl_weight * F.kl_div(q.log(), p, reduction='batchmean') - adv_weight * known_bce(prediction, y, known)

def train(args, method, config, seed, train_data, val, train_cache, val_cache, smoke=False):
    from model import perturb, frozen_denoiser
    seed_all(seed)
    for k, v in config.items():
        if k != 'learning_rate':
            setattr(args, k, v)
    args.lambda_nosise = args.lambda_noise
    model = make_model(args, method)
    flags = dnr_flags(method)
    generator = Generator(args).to(args.device) if is_dnr(method) and (not flags['heuristic_only']) else None
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=args.weight_decay)
    opt_g = torch.optim.Adam(generator.parameters(), lr=config['learning_rate'], weight_decay=args.weight_decay) if generator else None
    lr_schedule = torch.optim.lr_scheduler.StepLR(opt, args.decay_step, gamma=0.1)
    history = []
    best = -1.0
    bad = 0
    epochs = 2 if smoke else args.epochs
    participation = dict(generator_updates=0, adversarial_updates=0, kl_updates=0,
                         learned_noise_consumed_updates=0, augmented_denoiser_updates=0)
    for epoch in range(epochs):
        model.train()
        if generator:
            generator.train()
        active = generator is not None and epoch >= args.generator_switch
        epoch_seed = seed * 100000 + epoch
        seed_all(epoch_seed)
        seen = 0
        last = 0.0
        for ix, batch in batch_iterator(train_data, 8 if smoke else args.batch_size, args.device, True, epoch_seed):
            ids, scores = candidate_batch(train_cache, ix, args.device)
            y, known = labels_for(batch, ids)
            opt.zero_grad(set_to_none=True)
            target = y
            base = torch.randn_like(y) if flags['noise'] == 'G' else torch.distributions.Beta(2.0 if method.startswith('DNR-BL') else 0.5, 5.0 if method.startswith('DNR-BL') else 0.5).sample(y.shape).to(args.device) - 0.5
            can, user = model(batch, ids)
            if active:
                with torch.no_grad():
                    with frozen_denoiser(model):
                        c, u = model(batch, ids)
                        residual = generator.bn1(generator.fc1(c + u[:, None])).squeeze(-1)
                        z = perturb(target, base + 0.1 * F.normalize(residual, dim=1))
            else:
                z = perturb(target, base)
            main = model.forward_denoise(can, user, scores)
            loss = known_bce(main, y, known) + args.lambda_m * known_bce(model.forward_denoise(can, user, z.detach()), y, known)
            if args.lambda_rank:
                logits = torch.logit(main.clamp(1e-06, 1 - 1e-06))
                loss = loss + args.lambda_rank * list_loss(logits, y, known)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            participation['augmented_denoiser_updates'] += int(args.lambda_m > 0)
            participation['learned_noise_consumed_updates'] += int(active and participation['generator_updates'] > 0 and args.lambda_m > 0)
            if active:
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state() if torch.device(args.device).type == 'cuda' else None
                opt_g.zero_grad(set_to_none=True)
                objective = noise_objective(generator, model, batch, ids, scores, base, 0.1 if flags['adversarial'] else 0.0, args.lambda_kl if flags['regularization'] else 0.0)
                assert torch.isfinite(objective)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 5.0)
                opt_g.step()
                participation['generator_updates'] += 1
                participation['adversarial_updates'] += int(flags['adversarial'])
                participation['kl_updates'] += int(flags['regularization'] and args.lambda_kl > 0)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng)
            seen += len(ix)
            last = float(loss.detach())
        assert seen == len(train_data['user'])
        lr_schedule.step()
        validation = evaluate_model(model, method, val, val_cache, args.device)
        record = {'epoch': epoch, 'validation': validation, 'generator_active': active,
                  'participation': dict(participation), 'train_rows_covered': seen, 'loss': last}
        history.append(record)
        if validation['NDCG@6'] > best:
            best = validation['NDCG@6']
            bad = 0
            state = {'state_dict': {key: value.detach().clone() for key, value in model.state_dict().items()}, 'epoch': epoch, 'validation': validation, 'generator_active': active, 'config': config, 'participation': dict(participation)}
        else:
            bad += 1
        if not smoke and bad >= args.patience and (not generator or epoch >= args.generator_switch + 20):
            break
    winner = max(history, key=lambda r: r['validation']['NDCG@6'])
    assert state['epoch'] == winner['epoch']
    model.load_state_dict(state['state_dict'])
    model.eval()
    assert state['participation'] == winner['participation']
    result = {'method': method, 'seed': seed, 'config': config, 'learning_rate': config['learning_rate'], 'selected_epoch': winner['epoch'], 'generator_active': winner['generator_active'], 'participation': winner['participation'], 'validation': winner['validation'], 'validation_argmax_verified': True, 'test_evaluations': 0}
    return (model, result)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=(*DATASETS, 'all'), default='ml-1m')
    parser.add_argument('--method', choices=(*METHODS, 'all'), default='DNR-G')
    parser.add_argument('--seed', choices=tuple(map(str, SEEDS)) + ('all',), default='999')
    parser.add_argument('--device', default='cuda:0')
    cli = parser.parse_args()
    configure_numerics()
    device = torch.device(cli.device)
    if device.type == 'cpu':
        torch.set_num_threads(1)
    datasets = DATASETS if cli.dataset == 'all' else (cli.dataset,)
    methods = METHODS if cli.method == 'all' else (cli.method,)
    seeds = SEEDS if cli.seed == 'all' else (int(cli.seed),)
    configs = json.loads((ROOT / 'configs.json').read_text())
    output = csv.writer(sys.stdout)
    output.writerow(('dataset', 'method', 'seed', 'NDCG@6_x100', 'MAP@6_x100', 'AUC_x100',
                     'selected_epoch', 'generator_switch', 'generator_updates', 'adversarial_updates', 'kl_updates'))
    for ds in datasets:
        _, receipt = args_for(ds, device)
        for split in ('train', 'val'):
            assert sha(ROOT / 'data' / ds / f'{split}.npz') == receipt['splits'][split]['sha256']
            assert sha(ROOT / 'data' / ds / f'{split}_candidates.npz') == receipt['splits'][split]['candidates_sha256']
        train_data = arrays(ROOT / 'data' / ds / 'train.npz')
        val = arrays(ROOT / 'data' / ds / 'val.npz')
        assert not set(train_data['user']) & set(val['user'])
        train_cache = arrays(ROOT / 'data' / ds / 'train_candidates.npz')
        val_cache = arrays(ROOT / 'data' / ds / 'val_candidates.npz')
        for method in methods:
            results = []
            for seed in seeds:
                args, _ = args_for(ds, device)
                parent = next(full for full in FULL_METHODS if method == full or method.startswith(full + '-'))
                model, selected = train(args, method, configs[ds][parent], seed, train_data, val, train_cache, val_cache)
                counts = selected['participation']
                flags = dnr_flags(method)
                if not flags['heuristic_only']:
                    assert counts['generator_updates'] > 0
                    assert counts['learned_noise_consumed_updates'] > 0
                    assert counts['adversarial_updates'] > 0 if flags['adversarial'] else counts['adversarial_updates'] == 0
                    assert counts['kl_updates'] > 0 if flags['regularization'] else counts['kl_updates'] == 0
                else:
                    assert counts['generator_updates'] == counts['adversarial_updates'] == counts['kl_updates'] == 0
                assert sha(ROOT / 'data' / ds / 'test.npz') == receipt['splits']['test']['sha256']
                assert sha(ROOT / 'data' / ds / 'test_candidates.npz') == receipt['splits']['test']['candidates_sha256']
                test = arrays(ROOT / 'data' / ds / 'test.npz')
                test_cache = arrays(ROOT / 'data' / ds / 'test_candidates.npz')
                result = evaluate_model(model, method, test, test_cache, device)
                results.append(result)
                output.writerow((ds, method, seed, *(f'{result[key]*100:.6f}' for key in ('NDCG@6','MAP@6','AUC')),
                                 selected['selected_epoch'], selected['config']['generator_switch'],
                                 *(counts[key] for key in ('generator_updates', 'adversarial_updates', 'kl_updates'))))
                sys.stdout.flush()
                del model
            if len(results) > 1:
                output.writerow((ds, method, 'mean', *(f'{np.mean([row[key] for row in results])*100:.6f}' for key in ('NDCG@6','MAP@6','AUC')), '', '', '', '', ''))


if __name__ == '__main__':
    main()
