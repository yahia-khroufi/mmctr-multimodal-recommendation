# ===== Étape 1 : environnement, code baseline, données MicroLens_1M_x2 =====
import os, subprocess, sys, time, json
def sh(cmd):
    print('$', cmd); r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-3000:]); return r.returncode

ROOT = '/content/WWW2025_MMCTR_Challenge'
DATA = f'{ROOT}/data/MicroLens_1M_x2'
if not os.path.exists(ROOT):
    sh(f'git clone -q https://github.com/reczoo/WWW2025_MMCTR_Challenge.git {ROOT}')
sh('pip install -q fuxictr==2.3.10 polars 2>&1 | tail -2')
os.makedirs(DATA, exist_ok=True)
if not os.path.exists(f'{DATA}/item_raw_feature.parquet'):
    sh(f'wget -q -O /content/x2.zip "https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/resolve/master/MicroLens_1M_x2.zip"')
    sh(f'cd {DATA} && unzip -q -o /content/x2.zip && rm /content/x2.zip')
sh(f'ls -la {DATA}')

# Versions « légères » de train/valid/test : on enlève les colonnes non utilisées (timestamps)
import pandas as pd
KEEP = ['user_id', 'item_id', 'hist_seq', 'likes_level', 'views_level', 'label']
TRAIN_FRACTION = 1.0   # le prof autorise 50 % du train (0.5) si le GPU manque de temps ; le test est toujours complet
for n in ['train', 'valid', 'test_unlabeled']:
    out = f'{DATA}/{n}_slim.parquet'
    if not os.path.exists(out):
        df = pd.read_parquet(f'{DATA}/{n}.parquet', columns=KEEP)
        if n == 'train' and TRAIN_FRACTION < 1:
            df = df.sample(frac=TRAIN_FRACTION, random_state=42).reset_index(drop=True)
        if n == 'test_unlabeled':
            df['label'] = 0.0          # pas de label au test (valeur fictive, non utilisée)
        df.to_parquet(out, index=False); print(n, df.shape)
        del df

# Accélération du chargeur : on pré-calcule les colonnes item en tableaux numpy
# (résultat identique à la version d'origine, mais sans pandas.iloc à chaque batch)
p = f'{ROOT}/src/mmctr_dataloader.py'
src = open(p).read()
if 'FAST_ITEM_INFO' not in src:
    src = src.replace(
        "        self.item_info = pd.read_parquet(item_info)\n",
        "        self.item_info = pd.read_parquet(item_info)\n"
        "        self.item_arrays = {c: np.array(self.item_info[c].to_list()) for c in self.item_info.columns}  # FAST_ITEM_INFO\n")
    src = src.replace(
        "        item_info = self.item_info.iloc[batch_items]\n        item_dict = dict()\n        for col in item_info.columns:\n            if col in all_cols:\n                item_dict[col] = torch.from_numpy(np.array(item_info[col].to_list()))\n",
        "        item_dict = dict()\n        for col, arr in self.item_arrays.items():\n            if col in all_cols:\n                item_dict[col] = torch.from_numpy(arr[batch_items])\n")
    open(p, 'w').write(src)
print('patch dataloader :', 'FAST_ITEM_INFO' in open(p).read() and 'item_arrays.items()' in open(p).read())
sh('nvidia-smi -L; free -g | head -2; python -c "import fuxictr, torch; print(fuxictr.__version__, torch.__version__, torch.cuda.is_available())"')
sh(f'cat {ROOT}/src/__init__.py')
