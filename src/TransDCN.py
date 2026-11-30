# Task 2 : Transformer sur l'historique + attention cible (DIN) + réseau de croisement DCNv2
import torch
from torch import nn
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding, MLP_Block, DIN_Attention
from .DIN import DIN


class CrossNetV2(nn.Module):
    """x_{l+1} = x_0 * (W_l x_l + b_l) + x_l  (DCNv2)."""
    def __init__(self, dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
    def forward(self, x0):
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class TransDCN(DIN):
    def __init__(self, feature_map, model_id="TransDCN", gpu=-1, dnn_hidden_units=[1024, 512, 256],
                 dnn_activations="ReLU", attention_hidden_units=[512, 256], attention_dropout=0.1,
                 din_use_softmax=True, num_heads=4, num_layers=2, transformer_dropout=0.1,
                 num_cross_layers=3, max_len=64, extra_pooling=False, short_k=16, learning_rate=1e-3, embedding_dim=64, net_dropout=0,
                 batch_norm=True, accumulation_steps=1, embedding_regularizer=None, net_regularizer=None, **kwargs):
        if getattr(feature_map, "default_emb_dim", None) is None:
            feature_map.default_emb_dim = embedding_dim
        BaseModel.__init__(self, feature_map, model_id=model_id, gpu=gpu,
                           embedding_regularizer=embedding_regularizer, net_regularizer=net_regularizer, **kwargs)
        self.feature_map = feature_map
        self.embedding_dim = embedding_dim
        self.accumulation_steps = accumulation_steps
        self.item_info_dim = sum(spec.get("embedding_dim", embedding_dim)
                                 for spec in feature_map.features.values() if spec.get("source") == "item")
        d = self.item_info_dim
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        # Transformer sur la séquence des items vus (positions apprises)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=num_heads, dim_feedforward=2 * d,
                                           dropout=transformer_dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        # Attention cible (comme DIN) sur la séquence contextualisée
        self.attention = DIN_Attention(d, attention_units=attention_hidden_units, hidden_activations="ReLU",
                                       output_activation=None, dropout_rate=attention_dropout,
                                       use_softmax=din_use_softmax)
        # dimension d'entrée : caractéristiques de contexte (hors item et hors meta) + 4 vecteurs de taille d
        n_ctx = sum(1 for spec in feature_map.features.values()
                    if spec.get("type") != "meta" and spec.get("source") != "item")
        # extra_pooling : ajoute l'intérêt à long terme (max pooling) et à court terme
        # (moyenne des short_k dernières vidéos vues), comme la solution gagnante (TransAct)
        self.extra_pooling = extra_pooling
        self.short_k = short_k
        input_dim = n_ctx * embedding_dim + (6 if extra_pooling else 4) * d
        self.cross = CrossNetV2(input_dim, num_cross_layers)
        self.deep = MLP_Block(input_dim=input_dim, output_dim=None, hidden_units=dnn_hidden_units,
                              hidden_activations=dnn_activations, dropout_rates=net_dropout, batch_norm=batch_norm)
        self.fc = nn.Linear(input_dim + dnn_hidden_units[-1], 1)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        emb_list = []
        if batch_dict:
            emb_list.append(self.embedding_layer(batch_dict, flatten_emb=True))
        item_emb = self.embedding_layer(item_dict, flatten_emb=True)
        B = mask.shape[0]
        item_emb = item_emb.view(B, -1, self.item_info_dim)
        target = item_emb[:, -1, :]
        seq = item_emb[:, :-1, :]
        L = seq.shape[1]
        empty = mask.sum(1) == 0                                  # historique vide : on évite un masque entièrement vrai
        key_padding = (mask == 0) & ~empty.unsqueeze(1)
        h = self.transformer(seq + self.pos_emb[:, -L:, :], src_key_padding_mask=key_padding)
        h = h * mask.unsqueeze(-1)
        din_pool = self.attention(target, h, mask)
        mean_pool = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        emb_list += [target, din_pool, mean_pool, target * din_pool]
        if self.extra_pooling:
            m = mask.unsqueeze(-1) > 0
            max_pool = torch.where(m, h, torch.full_like(h, -1e4)).max(1).values
            max_pool = torch.where(empty.unsqueeze(-1), torch.zeros_like(max_pool), max_pool)
            # rang de chaque vidéo valide en partant de la fin (1 = la plus récente)
            rank = torch.flip(torch.cumsum(torch.flip(mask.float(), [1]), 1), [1])
            short_m = ((mask > 0) & (rank <= self.short_k)).float().unsqueeze(-1)
            short_pool = (h * short_m).sum(1) / short_m.sum(1).clamp(min=1)
            emb_list += [max_pool, short_pool]
        x = torch.cat(emb_list, dim=-1)
        logit = self.fc(torch.cat([self.cross(x), self.deep(x)], dim=-1))
        return {"y_pred": self.output_activation(logit)}
