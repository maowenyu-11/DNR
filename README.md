```bash
cd DNR
python -m pip install -r requirements.txt
python run.py --dataset ml-1m --method DNR-G --seed 999
python run.py --dataset ml-1m --method DNR-B --seed 999
python run.py --dataset ml-1m --method DNR-BL --seed 999
python run.py --dataset ml-1m --method DNR-G-noadv --seed 999
python run.py --dataset ml-1m --method DNR-G-nokl --seed 999
python run.py --dataset ml-1m --method DNR-G-heuristic --seed 999
python run.py --dataset all --method all --seed all
```
