from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F

class DNN(nn.Module):

    def __init__(self, in_dim, hidden_dims, out_dim=1, dropout_rate=0.0, do_batch_norm=True):
        super(DNN, self).__init__()
        self.in_dim = in_dim
        layers = []
        linear_layer = nn.Linear(in_dim, hidden_dims)
        layers.append(linear_layer)
        in_dim = hidden_dims
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        if do_batch_norm:
            layers.append(nn.LayerNorm(hidden_dims))
        last_layer = nn.Linear(in_dim, out_dim)
        layers.append(last_layer)
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        inputs = inputs.view(-1, self.in_dim)
        logit = self.layers(inputs)
        return logit

class StateEncoder(nn.Module):

    def __init__(self, args):
        super(StateEncoder, self).__init__()
        self.attn_n_head = args.transformer_n_head
        self.hidden_dims = args.hidden_dims
        self.dropout = args.dropout
        self.data_latent_dim = args.data_latent_dim
        self.uIDEmb = nn.Embedding(args.user_num, args.data_latent_dim)
        self.iIDEmb = nn.Embedding(args.item_num + 1, args.data_latent_dim)
        self.is_user = args.is_user
        self.is_feedback = args.is_feedback
        self.encDropout = nn.Dropout(self.dropout)
        self.encNorm = nn.LayerNorm(args.data_latent_dim)
        self.max_len = args.max_len
        self.posEmb = nn.Embedding(self.max_len, args.data_latent_dim)
        self.register_buffer('pos_emb_getter', torch.arange(self.max_len, dtype=torch.long), persistent=False)
        self.register_buffer('attn_mask', ~torch.tril(torch.ones((self.max_len, self.max_len), dtype=torch.bool)), persistent=False)
        self.linear_layer = nn.Linear(args.data_latent_dim, args.hidden_dims)
        encoder_layer = nn.TransformerEncoderLayer(d_model=args.hidden_dims, dim_feedforward=args.hidden_dims, nhead=args.transformer_n_head, dropout=args.dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=args.transformer_n_layer)
        self.feedbackEncoder = nn.Embedding(2, args.data_latent_dim)
        self.feedbackDropout = nn.Dropout(self.dropout)
        self.feedbackNorm = nn.LayerNorm(args.data_latent_dim)
        self.stateNorm = nn.LayerNorm(args.data_latent_dim)
        self.finalStateLayer = DNN(self.hidden_dims, self.hidden_dims, self.data_latent_dim, dropout_rate=self.dropout, do_batch_norm=True)

    def forward(self, batch):
        B = len(batch[0])
        user_enc = self.uIDEmb(batch[0]).unsqueeze(1).repeat(1, self.max_len, 1)
        history_enc = self.iIDEmb(batch[1].long())
        history_enc = history_enc.view(B, self.max_len, self.data_latent_dim)
        pos_emb = self.posEmb(self.pos_emb_getter).view(1, self.max_len, self.data_latent_dim)
        feedback_emb = self.feedbackEncoder(batch[2].long())
        if self.is_user and self.is_feedback:
            seq_enc = self.linear_layer(self.encNorm(self.encDropout(history_enc + pos_emb + feedback_emb + user_enc)))
        elif self.is_feedback:
            seq_enc = self.linear_layer(self.encNorm(self.encDropout(history_enc + pos_emb + feedback_emb)))
        elif self.is_user:
            seq_enc = self.linear_layer(self.encNorm(self.encDropout(history_enc + pos_emb + user_enc)))
        else:
            seq_enc = self.linear_layer(self.encNorm(self.encDropout(history_enc + pos_emb)))
        output_seq = self.transformer(seq_enc, mask=self.attn_mask.to(torch.bool))
        hist_enc = output_seq[:, -1, :].view(B, self.hidden_dims)
        state = self.stateNorm(self.finalStateLayer(hist_enc))
        return state

class Denoiser(nn.Module):

    def __init__(self, args):
        super(Denoiser, self).__init__()
        self.hidden_dims = args.hidden_dims
        self.his_enc = StateEncoder(args)
        self.stage1_choose = args.stage1_choose
        self.PosEmb = nn.Embedding(self.stage1_choose, self.hidden_dims)
        self.register_buffer('pos_emb_getter', torch.arange(self.stage1_choose, dtype=torch.long), persistent=False)
        self.register_buffer('attn_mask', ~torch.tril(torch.ones((self.stage1_choose, self.stage1_choose), dtype=torch.bool)), persistent=False)
        self.fc1 = nn.Linear(self.hidden_dims, self.hidden_dims)
        self.bn1 = nn.BatchNorm1d(self.hidden_dims)
        self.fc2 = nn.Linear(self.hidden_dims, 1)
        self.bn2 = nn.BatchNorm1d(self.hidden_dims)
        self.fc3 = nn.Linear(self.stage1_choose, self.hidden_dims)
        self.bn3 = nn.BatchNorm1d(self.hidden_dims)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_dims, dim_feedforward=self.hidden_dims, nhead=args.transformer_n_head, dropout=args.dropout, batch_first=True)
        self.CanEncoder = nn.TransformerEncoder(encoder_layer, num_layers=args.transformer_n_layer)
        self.lambda_noise = args.lambda_nosise
        self.lambda_his = args.lambda_his
        self.lambda_m = args.lambda_m
        self.lambda_n = args.lambda_n
        self.dropout = nn.Dropout(p=args.dropout)

    def forward(self, batch, candidate_indicies):
        user_state = self.his_enc(batch)
        candidate_item_emb = self.his_enc.iIDEmb(candidate_indicies)
        pos_emb = self.PosEmb(self.pos_emb_getter).view(1, self.stage1_choose, self.hidden_dims)
        pv_E = candidate_item_emb + pos_emb
        Can_encoder_output = self.dropout(torch.tanh(self.fc1(self.bn1(self.CanEncoder(pv_E, mask=self.attn_mask).reshape(-1, self.hidden_dims)))).reshape(-1, self.stage1_choose, self.hidden_dims))
        return (Can_encoder_output, user_state)

    def forward_denoise(self, can, user, x_t):
        x_t = self.bn3(self.fc3(x_t))
        fc2 = self.fc2(can + self.lambda_his * user.unsqueeze(1).repeat(1, self.stage1_choose, 1) + self.lambda_noise * x_t.unsqueeze(1).repeat(1, self.stage1_choose, 1))
        score = torch.sigmoid(fc2.view(-1, self.stage1_choose))
        return score

    def forward_eval(self, batch, candidate_score, candidate_indicies):
        candidate_indicies = candidate_indicies.long()
        candidate_item_emb = self.his_enc.iIDEmb(candidate_indicies)
        user_state = self.his_enc(batch)
        candidate_score = self.bn3(self.fc3(candidate_score))
        pos_emb = self.PosEmb(self.pos_emb_getter).view(1, self.stage1_choose, self.hidden_dims)
        pv_E = candidate_item_emb + pos_emb
        Can_encoder_output = self.dropout(torch.tanh(self.fc1(self.bn1(self.CanEncoder(pv_E, mask=self.attn_mask).reshape(-1, self.hidden_dims)))).reshape(-1, self.stage1_choose, self.hidden_dims))
        fc2 = self.fc2(Can_encoder_output + self.lambda_his * user_state.unsqueeze(1).repeat(1, self.stage1_choose, 1) + self.lambda_noise * candidate_score.unsqueeze(1).repeat(1, self.stage1_choose, 1))
        score = torch.sigmoid(fc2.view(-1, self.stage1_choose))
        return score

class Generator(nn.Module):

    def __init__(self, args):
        super(Generator, self).__init__()
        self.hidden_dims = args.hidden_dims
        self.stage1_choose = args.stage1_choose
        self.fc1 = nn.Linear(self.hidden_dims, 1)
        self.bn1 = nn.BatchNorm1d(self.stage1_choose)

    def add_noise(self, candidate_state, user_state, labels):
        x_t = labels + 0.1 * F.normalize(self.bn1(self.fc1(candidate_state + user_state.unsqueeze(1).repeat(1, self.stage1_choose, 1))).squeeze(-1), p=2, dim=1)
        x_t = (x_t - x_t.min(dim=1, keepdim=True)[0]) / (x_t.max(dim=1, keepdim=True)[0] - x_t.min(dim=1, keepdim=True)[0]).clamp_min(torch.finfo(x_t.dtype).eps)
        return x_t

    def add_noise_sim(self, labels):
        alpha = 0.5
        beta = 0.5
        beta_dist = torch.distributions.Beta(alpha, beta)
        noise = (beta_dist.sample(labels.shape) - 0.5).to(labels.device)
        x_t = labels + 0.1 * noise
        x_t = (x_t - x_t.min(dim=1, keepdim=True)[0]) / (x_t.max(dim=1, keepdim=True)[0] - x_t.min(dim=1, keepdim=True)[0]).clamp_min(torch.finfo(x_t.dtype).eps)
        return x_t

def compact_history(batch, padding):
    his, feedback = (batch[1], batch[2])
    valid = his.ne(padding)
    order = torch.argsort(~valid, dim=1, stable=True)
    return (his.gather(1, order), feedback.gather(1, order), valid.sum(1))

class HistoryState(StateEncoder):

    def __init__(self, args):
        super().__init__(args)
        self.padding = args.item_num

    def forward(self, batch):
        his, feedback, length = compact_history(batch, self.padding)
        mask = his.ne(self.padding).unsqueeze(-1)
        x = self.iIDEmb(his) + self.posEmb(self.pos_emb_getter)[None]
        if self.is_feedback:
            x = x + self.feedbackEncoder(feedback.long())
        x = self.linear_layer(self.encNorm(self.encDropout(x))) * mask
        sequence = self.transformer(x, mask=self.attn_mask)
        last = sequence[torch.arange(len(his), device=his.device), length.clamp_min(1) - 1]
        return self.stateNorm(self.finalStateLayer(last))

class CleanDenoiser(Denoiser):

    def __init__(self, args):
        super().__init__(args)
        self.his_enc = HistoryState(args)

def labels_for(batch, candidates):
    matches = candidates[:, :, None].eq(batch[3][:, None, :]) & batch[5][:, None, :]
    assert torch.all(matches.sum(1)[batch[5]] == 1)
    assert torch.all(matches.sum(-1) <= 1)
    labels = (matches * batch[4][:, None, :]).sum(-1)
    assert torch.isin(labels, torch.tensor([0.0, 1.0], device=labels.device)).all()
    return (labels, torch.ones_like(labels, dtype=torch.bool))

def known_bce(pred, labels, known, logits=False):
    function = F.binary_cross_entropy_with_logits if logits else F.binary_cross_entropy
    return function(pred[known], labels[known])

@contextmanager
def frozen_denoiser(model):
    modes = [(m, m.training) for m in model.modules()]
    requires = [(p, p.requires_grad) for p in model.parameters()]
    model.eval().requires_grad_(False)
    try:
        yield
    finally:
        for p, v in requires:
            p.requires_grad_(v)
        for m, v in modes:
            m.training = v

def perturb(labels, noise):
    out = labels + 0.1 * noise
    return (out - out.amin(1, keepdim=True)) / (out.amax(1, keepdim=True) - out.amin(1, keepdim=True)).clamp_min(1e-07)
