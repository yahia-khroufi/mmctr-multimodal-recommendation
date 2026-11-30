# ===== Étape 2 (Task 1) : embeddings multimodaux d'items, dimension 128 =====
import os, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
ROOT = '/content/WWW2025_MMCTR_Challenge'; DATA = f'{ROOT}/data/MicroLens_1M_x2'; OUT = '/content/mmctr_out'
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42); np.random.seed(42)

info = pd.read_parquet(f'{DATA}/item_info.parquet')                 # item 0 = padding, ids 0..91717
N = len(info); assert (info.item_id.values == np.arange(N)).all()
raw = pd.read_parquet(f'{DATA}/item_raw_feature.parquet',
                      columns=['item_id', 'item_title', 'item_title_cn', 'txt_emb_BERT', 'img_emb_CLIPRN50'])
ids = raw.item_id.values
def full(col, dim):
    out = np.zeros((N, dim), np.float32); out[ids] = np.stack(raw[col].values).astype(np.float32); return out
X_bert = full('txt_emb_BERT', 768)          # texte (BERT fourni)
X_clip = full('img_emb_CLIPRN50', 1024)     # image de couverture (CLIP RN50 fourni)

# --- 3e modalité : nouvel encodeur de texte open source (multilingual-E5) sur le titre chinois d'origine
from transformers import AutoTokenizer, AutoModel
E5 = 'intfloat/multilingual-e5-base'
tok = AutoTokenizer.from_pretrained(E5); enc = AutoModel.from_pretrained(E5).to(dev).half().eval()
titles = raw.item_title_cn.fillna(raw.item_title).fillna('').tolist()
vecs = []; t0 = time.time()
with torch.no_grad():
    for i in range(0, len(titles), 256):
        b = tok(['query: ' + t for t in titles[i:i+256]], padding=True, truncation=True, max_length=64, return_tensors='pt').to(dev)
        h = enc(**b).last_hidden_state.float()
        m = b['attention_mask'].unsqueeze(-1).float()
        vecs.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy())
X_e5 = np.zeros((N, 768), np.float32); X_e5[ids] = np.concatenate(vecs)
print(f'E5 : {len(titles)} titres encodés en {time.time()-t0:.0f}s')
del enc; torch.cuda.empty_cache()

def zscore(X):
    Z = X.copy(); m = X[1:].mean(0); s = X[1:].std(0) + 1e-6; Z[1:] = (X[1:] - m) / s; Z[0] = 0; return Z
MOD = {'bert': zscore(X_bert), 'clip': zscore(X_clip), 'e5': zscore(X_e5)}

def pca128(X):
    Y = np.zeros((N, 128), np.float32); Y[1:] = PCA(128, random_state=42).fit_transform(X[1:]); return Y

EMB = {}
EMB['fourni'] = np.stack(info.item_emb_d128.values).astype(np.float32)           # baseline des organisateurs
EMB['texte_seul'] = pca128(MOD['bert'])
EMB['image_seule'] = pca128(MOD['clip'])
EMB['concat_pca'] = pca128(np.concatenate([MOD['bert'], MOD['clip']], 1))

# --- Paires d'items consécutifs dans les historiques (données utilisateurs d'entraînement uniquement)
tr = pd.read_parquet(f'{DATA}/train_slim.parquet', columns=['user_id', 'hist_seq'])
tr = tr.drop_duplicates('user_id', keep='last')                    # un historique par utilisateur
H = np.stack(tr.hist_seq.values); del tr
a, b = H[:, :-1].ravel(), H[:, 1:].ravel()
ok = (a > 0) & (b > 0) & (a != b)
pairs = np.unique(np.stack([a[ok], b[ok]], 1), axis=0)
rng = np.random.default_rng(42); pairs = pairs[rng.permutation(len(pairs))[:3_000_000]]
print('paires d\'entraînement :', len(pairs))

class GatedFusion(nn.Module):
    """Projette chaque modalité en 128 d, puis les fusionne avec des poids appris par item (gate)."""
    def __init__(self, dims, d=128, fixed=False):
        super().__init__()
        self.fixed = fixed
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, d)) for k in dims])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in dims])
        self.gate = nn.Sequential(nn.Linear(d * len(dims), 128), nn.ReLU(), nn.Linear(128, len(dims)))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
    def forward(self, xs):
        hs = [n(p(x)) for p, n, x in zip(self.proj, self.norm, xs)]
        Hm = torch.stack(hs, 1)                                   # B x M x d
        if self.fixed:
            w = torch.full(Hm.shape[:2], 1.0 / Hm.shape[1], device=Hm.device)
        else:
            w = torch.softmax(self.gate(torch.cat(hs, -1)), -1)      # B x M  (poids adaptatifs)
        return F.normalize((w.unsqueeze(-1) * Hm).sum(1), dim=-1), w

def train_fusion(names, fixed=False, epochs=3, bs=4096):
    T = [torch.tensor(MOD[n], device=dev) for n in names]
    model = GatedFusion([t.shape[1] for t in T], fixed=fixed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    P = torch.tensor(pairs, device=dev)
    for ep in range(epochs):
        perm = torch.randperm(len(P), device=dev); tot = 0
        for s in range(0, len(P), bs):
            idx = P[perm[s:s+bs]]
            ea, _ = model([t[idx[:, 0]] for t in T]); eb, _ = model([t[idx[:, 1]] for t in T])
            logits = model.logit_scale.exp().clamp(max=100) * ea @ eb.T
            lab = torch.arange(len(idx), device=dev)
            loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f'  {"poids fixes" if fixed else "gate"} {names} epoch {ep+1}: loss {tot / (len(P) // bs + 1):.4f}')
    model.eval(); outs, ws = [], []
    with torch.no_grad():
        for s in range(0, N, 8192):
            e, w = model([t[s:s+8192] for t in T]); outs.append(e.cpu().numpy()); ws.append(w.cpu().numpy())
    E = np.concatenate(outs).astype(np.float32); W = np.concatenate(ws); E[0] = 0
    return E, W

GATE_STATS = {}
for name, mods, fixed in [('poids_fixes', ['bert', 'clip', 'e5'], True),
                          ('gate', ['bert', 'clip', 'e5'], False)]:
    t0 = time.time(); E, W = train_fusion(mods, fixed)
    EMB[name] = E; GATE_STATS[name] = dict(zip(mods, W[1:].mean(0).round(4).tolist()))
    print(name, 'en', round(time.time() - t0), 's | poids moyens :', GATE_STATS[name])

# --- Sauvegarde : un item_info par variante (même format que l'original)
for name, E in EMB.items():
    df = info[['item_id', 'item_tags']].copy()
    df['item_emb_d128'] = list(E.astype(np.float32))
    df.to_parquet(f'{DATA}/item_info_{name}.parquet', index=False)
    np.save(f'{OUT}/emb_{name}.npy', E)
json.dump(GATE_STATS, open(f'{OUT}/gate_stats.json', 'w'), indent=2)
print('variantes enregistrées :', list(EMB))
