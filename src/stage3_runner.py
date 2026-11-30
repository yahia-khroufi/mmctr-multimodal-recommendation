# ===== Étape 3 : entraînement / évaluation avec FuxiCTR (DIN pour la Task 1, TransDCN pour la Task 2) =====
import os, re, yaml, json, time, shutil, subprocess, zipfile, pandas as pd
ROOT = '/content/WWW2025_MMCTR_Challenge'; OUT = '/content/mmctr_out'; CFG = f'{ROOT}/config/mmctr'
os.makedirs(CFG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
D = './data/MicroLens_1M_x2'
FEATS = [
    {'name': 'user_id', 'active': True, 'dtype': 'int', 'type': 'meta'},
    {'name': 'hist_seq', 'active': True, 'dtype': 'int', 'type': 'meta'},
    {'name': 'likes_level', 'active': True, 'dtype': 'int', 'type': 'categorical', 'vocab_size': 11},
    {'name': 'views_level', 'active': True, 'dtype': 'int', 'type': 'categorical', 'vocab_size': 11},
    {'name': 'item_id', 'active': True, 'dtype': 'int', 'type': 'categorical', 'vocab_size': 91718, 'source': 'item'},
    {'name': 'item_tags', 'active': True, 'dtype': 'int', 'type': 'sequence', 'max_len': 5, 'vocab_size': 11740, 'source': 'item'},
    {'name': 'item_emb_d128', 'active': True, 'dtype': 'float', 'type': 'embedding', 'source': 'item', 'pretrain_dim': 128},
]
def dataset_entry(variant):
    return {'data_root': './data/', 'data_format': 'parquet',
            'train_data': f'{D}/train_slim.parquet', 'valid_data': f'{D}/valid_slim.parquet',
            'test_data': f'{D}/test_unlabeled_slim.parquet', 'item_info': f'{D}/item_info_{variant}.parquet',
            'rebuild_dataset': False, 'feature_cols': FEATS, 'label_col': {'name': 'label', 'dtype': 'float'}}

base_din = yaml.safe_load(open(f'{ROOT}/config/din_config/model_config.yaml'))
# Hyperparamètres du DIN (grille de la baseline ; seuls les 5 paramètres autorisés peuvent varier en Task 1)
DIN_PARAMS = dict(base_din['DIN_default'], embedding_dim=64, embedding_regularizer=1.e-6, net_regularizer=0,
                  net_dropout=0.1, dnn_hidden_units=[1024, 512, 256], din_use_softmax=True,
                  learning_rate=1.e-3, batch_size=8192)
TRANSDCN_PARAMS = dict(model='TransDCN', loss='binary_crossentropy', metrics=['AUC', 'logloss'],
                       task='binary_classification', optimizer='adam', learning_rate=1.e-3,
                       embedding_regularizer=1.e-6, net_regularizer=0, batch_size=8192, embedding_dim=64,
                       num_heads=4, num_layers=2, transformer_dropout=0.1, num_cross_layers=3,
                       dnn_hidden_units=[1024, 512, 256], dnn_activations='ReLU', attention_hidden_units=[512, 256],
                       attention_dropout=0.1, din_use_softmax=True, net_dropout=0.1, batch_norm=True,
                       epochs=100, shuffle=True, seed=20242025, monitor='AUC', monitor_mode='max', max_len=64,
                       accumulation_steps=1)

def write_config(experiments):
    """experiments : liste de (expid, params, variante d'embedding)."""
    ds = {f'MLx2_{v}': dataset_entry(v) for _, _, v in experiments}
    for _, _, v in experiments:
        os.makedirs(f'{ROOT}/data/MLx2_{v}', exist_ok=True)
    mc = {'Base': base_din['Base']}
    for expid, params, v in experiments:
        mc[expid] = dict(params, dataset_id=f'MLx2_{v}')
    old_ds = yaml.safe_load(open(f'{CFG}/dataset_config.yaml')) if os.path.exists(f'{CFG}/dataset_config.yaml') else {}
    old_mc = yaml.safe_load(open(f'{CFG}/model_config.yaml')) if os.path.exists(f'{CFG}/model_config.yaml') else {}
    old_ds.update(ds); old_mc.update(mc)
    yaml.safe_dump(old_ds, open(f'{CFG}/dataset_config.yaml', 'w'), sort_keys=False)
    yaml.safe_dump(old_mc, open(f'{CFG}/model_config.yaml', 'w'), sort_keys=False)

RESULTS_FILE = f'{OUT}/resultats_mmctr.json'
RESULTS = json.load(open(RESULTS_FILE)) if os.path.exists(RESULTS_FILE) else {}

def run(expid, gpu=0):
    t0 = time.time(); log = f'{OUT}/log_{expid}.txt'
    with open(log, 'w') as f:
        p = subprocess.run(f'cd {ROOT} && python run_expid.py --config config/mmctr --expid {expid} --gpu {gpu}',
                           shell=True, stdout=f, stderr=subprocess.STDOUT)
    txt = open(log).read()
    m = re.findall(r'\[Metrics\] AUC: ([0-9.]+) - logloss: ([0-9.]+)', txt)
    epochs = len(re.findall(r'Train loss', txt))
    if p.returncode != 0 or not m:
        print(f'ÉCHEC {expid} (code {p.returncode})'); print(txt[-3000:]); return None
    auc, ll = map(float, m[-1])
    RESULTS[expid] = {'valid_AUC': auc, 'valid_logloss': ll, 'minutes': round((time.time() - t0) / 60, 1), 'epochs_log': epochs}
    json.dump(RESULTS, open(RESULTS_FILE, 'w'), indent=2)
    print(f'{expid} : AUC valid = {auc:.4f} | logloss = {ll:.4f} | {RESULTS[expid]["minutes"]} min')
    return auc

def predict(expid, gpu=0):
    """Prédit le test et crée le zip de soumission Codabench (colonnes ID, Task1&2)."""
    log = f'{OUT}/log_pred_{expid}.txt'
    with open(log, 'w') as f:
        subprocess.run(f'cd {ROOT} && python prediction.py --config config/mmctr --expid {expid} --gpu {gpu}',
                       shell=True, stdout=f, stderr=subprocess.STDOUT)
    sub = pd.read_csv(f'{ROOT}/submission/prediction.csv')
    sub = sub.rename(columns={sub.columns[1]: 'Task1&2'})
    d = f'{OUT}/sub_{expid}'; os.makedirs(d, exist_ok=True)
    sub.to_csv(f'{d}/prediction.csv', index=False)
    with zipfile.ZipFile(f'{OUT}/submission_{expid}.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(f'{d}/prediction.csv', 'prediction.csv')
    print(expid, '->', f'{OUT}/submission_{expid}.zip', sub.shape, sub['Task1&2'].describe()[['mean', 'min', 'max']].round(4).to_dict())
