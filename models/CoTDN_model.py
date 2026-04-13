import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.time_features import (
    weekday_to_daytype_torch,
    hour_to_period4_torch,
    slot_to_period_torch,
)


class CoTDNTowerUserCatTimeEffect(nn.Module):
    def __init__(self, n_users, n_pois, n_cats,
                 embed_dim=128, hidden_dim=128, attn_dim=64, num_heads=4,
                 time_mode="time_slot", time_slots=12,
                 gamma=0.5, alpha=0.5,
                 bias_dim=64, dropout=0.3, gate_floor=0.02,
                 n_periods: int = 4,
                 phi_topk: int = 200,
                 use_phi: bool = False,
                 eta_phi_init: float = 0.1,
                 phi_idx: Optional[torch.Tensor] = None,
                 phi_val: Optional[torch.Tensor] = None,
                 poi_cat_ids: Optional[torch.Tensor] = None):
        super().__init__()
        self.gate_floor = float(gate_floor)
        self.n_users = int(n_users)
        self.n_pois = int(n_pois)
        self.n_cats = int(n_cats)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.bias_dim = int(bias_dim)
        self.time_mode = time_mode
        self.time_slots = int(time_slots)
        self.n_periods = int(n_periods)

        self.use_phi = bool(use_phi)
        self.phi_topk = int(phi_topk)
        init = float(eta_phi_init)
        init = max(init, 1e-6)
        self.raw_eta_phi = nn.Parameter(torch.tensor(math.log(math.exp(init) - 1.0), dtype=torch.float32))

        assert attn_dim % num_heads == 0
        self.d_k = attn_dim // num_heads
        aux_dim = embed_dim // 4
        self.aux_dim = aux_dim

        self.user_emb = nn.Embedding(self.n_users + 1, embed_dim, padding_idx=0)
        self.poi_emb = nn.Embedding(self.n_pois + 1, embed_dim, padding_idx=0)
        self.cat_emb = nn.Embedding(self.n_cats + 1, aux_dim, padding_idx=0)

        if self.time_mode in ("hour_weekday", "hour_only"):
            self.time_a_emb = nn.Embedding(24, aux_dim)
            slot_vocab = 24
        else:
            self.time_a_emb = nn.Embedding(self.time_slots, aux_dim)
            slot_vocab = self.time_slots
        self.time_b_emb = nn.Embedding(7, aux_dim)
        self.dist_proj = nn.Linear(1, aux_dim)

        gru_in = embed_dim + aux_dim * 4
        self.gru = nn.GRU(gru_in, hidden_dim, batch_first=True, dropout=dropout, num_layers=3)

        self.Wq = nn.ModuleList([nn.Linear(embed_dim, attn_dim) for _ in range(num_heads)])
        self.Wk = nn.ModuleList([nn.Linear(embed_dim, attn_dim) for _ in range(num_heads)])
        self.Wv = nn.ModuleList([nn.Linear(embed_dim, attn_dim) for _ in range(num_heads)])
        self.Wo = nn.Linear(attn_dim * num_heads, embed_dim)

        self.poi_feature_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, aux_dim),
            nn.ReLU(),
        )

        fuse_in = hidden_dim + embed_dim + aux_dim
        self.user_ffn = nn.Sequential(
            nn.Linear(fuse_in, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
        )

        self.cat_bias_emb = nn.Embedding(self.n_cats + 1, bias_dim, padding_idx=0)
        self.cat_bias_scalar = nn.Embedding(self.n_cats + 1, 1, padding_idx=0)
        nn.init.zeros_(self.cat_bias_scalar.weight)

        self.bias_mlp = nn.Sequential(
            nn.Linear(embed_dim + aux_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, bias_dim),
        )

        self.time_global_mlp = nn.Sequential(
            nn.Linear(aux_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, bias_dim),
        )
        self.cat_global_scalar = nn.Embedding(self.n_cats + 1, 1, padding_idx=0)
        nn.init.zeros_(self.cat_global_scalar.weight)

        self.gate_bias = nn.Parameter(torch.tensor(-1.38629436, dtype=torch.float32))
        self.user_gate_proj = nn.Linear(embed_dim, 1, bias=False)
        self.daytype_gate = nn.Embedding(2, 1)
        self.period_gate = nn.Embedding(self.n_periods, 1)
        self.slot_gate = nn.Embedding(int(slot_vocab), 1)

        with torch.no_grad():
            nn.init.zeros_(self.user_gate_proj.weight)
            nn.init.zeros_(self.daytype_gate.weight)
            nn.init.zeros_(self.period_gate.weight)
            nn.init.zeros_(self.slot_gate.weight)

        self.register_buffer("all_poi_ids", torch.arange(1, self.n_pois + 1, dtype=torch.long))

        if phi_idx is None:
            phi_idx = torch.full((self.n_pois + 1, self.phi_topk), -1, dtype=torch.long)
        if phi_val is None:
            phi_val = torch.zeros((self.n_pois + 1, self.phi_topk), dtype=torch.float32)
        if phi_idx.shape != (self.n_pois + 1, self.phi_topk) or phi_val.shape != (self.n_pois + 1, self.phi_topk):
            raise ValueError(f"phi_idx/phi_val shape must be {(self.n_pois + 1, self.phi_topk)}")

        self.register_buffer("phi_idx", phi_idx.long())
        self.register_buffer("phi_val", phi_val.float())

        if poi_cat_ids is None:
            poi_cat_ids = torch.zeros(self.n_pois + 1, dtype=torch.long)
        else:
            if poi_cat_ids.shape[0] != self.n_pois + 1:
                raise ValueError("poi_cat_ids must be length n_pois+1 (include padding idx 0)")
        self.register_buffer("poi_cat_ids", poi_cat_ids.long())

    def _cur_time_embed(self, batch) -> torch.Tensor:
        cur_a = batch["cur_time_feat"][:, 0]
        cur_b = batch["cur_time_feat"][:, 1]
        return torch.cat([self.time_a_emb(cur_a), self.time_b_emb(cur_b)], dim=-1)

    def get_user_vector(self, batch):
        user_e = self.user_emb(batch["user"])

        seq_poi_e = self.poi_emb(batch["seq_pois"])
        seq_cat_e = self.cat_emb(batch["seq_cats"])
        seq_ta_e = self.time_a_emb(batch["seq_time_a"])
        seq_tb_e = self.time_b_emb(batch["seq_time_b"])
        seq_dist_e = self.dist_proj(batch["seq_dists"].unsqueeze(-1))

        seq_e = torch.cat([seq_poi_e, seq_cat_e, seq_ta_e, seq_tb_e, seq_dist_e], dim=-1)

        seq_mask = (batch["seq_pois"] != 0)
        lengths = seq_mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(seq_e, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        gru_hidden = h[-1]

        hist_e = self.poi_emb(batch["hist_pois"])
        hist_mask = (batch["hist_pois"] != 0)

        head_outs = []
        Q_base = user_e.unsqueeze(1)
        for l in range(self.num_heads):
            Q = self.Wq[l](Q_base)
            K = self.Wk[l](hist_e)
            V = self.Wv[l](hist_e)

            scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(self.d_k)
            rel_time = batch["rel_time"].unsqueeze(1)
            scores = scores * torch.tanh(rel_time)
            scores = scores.masked_fill(~hist_mask.unsqueeze(1), -1e9)

            probs = F.softmax(scores, dim=-1)
            out = torch.matmul(probs, V).squeeze(1)
            head_outs.append(out)

        attn_out = self.Wo(torch.cat(head_outs, dim=-1))
        poi_feat = self.poi_feature_ffn(seq_poi_e.mean(dim=1))
        user_vec = self.user_ffn(torch.cat([gru_hidden, attn_out, poi_feat], dim=-1))
        return user_vec

    def time_bias_components(self, batch):
        user_e = self.user_emb(batch["user"])
        cur_t = self._cur_time_embed(batch)

        g_personal = self.bias_mlp(torch.cat([user_e, cur_t], dim=-1))
        h_global = self.time_global_mlp(cur_t)

        poi_ids = self.all_poi_ids.to(batch["user"].device)
        poi_cats = self.poi_cat_ids[poi_ids]
        cat_vecs = self.cat_bias_emb(poi_cats)

        b_personal = self.cat_bias_scalar(poi_cats).squeeze(-1)
        b_global = self.cat_global_scalar(poi_cats).squeeze(-1)

        lp = torch.matmul(g_personal, cat_vecs.t()) + b_personal.unsqueeze(0)
        lg = torch.matmul(h_global, cat_vecs.t()) + b_global.unsqueeze(0)
        return lp, lg

    def lambda_gate(self, batch) -> torch.Tensor:
        user_e = self.user_emb(batch["user"])

        if "cur_daytype" in batch:
            daytype = batch["cur_daytype"].long()
        else:
            daytype = weekday_to_daytype_torch(batch["cur_time_feat"][:, 1].long())

        if "cur_period" in batch:
            period = batch["cur_period"].long()
        else:
            if self.time_mode in ("hour_weekday", "hour_only"):
                period = hour_to_period4_torch(batch["cur_time_feat"][:, 0].long())
            else:
                period = slot_to_period_torch(batch["cur_time_feat"][:, 0].long(), self.time_slots, self.n_periods)

        if "cur_slot" in batch:
            slot = batch["cur_slot"].long()
        else:
            slot = batch["cur_time_feat"][:, 0].long()

        daytype = torch.clamp(daytype, 0, 1)
        period = torch.clamp(period, 0, self.n_periods - 1)
        slot = torch.clamp(slot, 0, self.slot_gate.num_embeddings - 1)

        raw = (
            self.gate_bias
            + self.user_gate_proj(user_e)
            + self.daytype_gate(daytype)
            + self.period_gate(period)
            + self.slot_gate(slot)
        )

        lam = torch.sigmoid(raw)
        gf = self.gate_floor
        return gf + (1.0 - 2.0 * gf) * lam

    def _phi_from_last_poi(self, last_poi: torch.Tensor, out_shape: torch.Size, device: torch.device) -> torch.Tensor:
        if not self.use_phi:
            return torch.zeros(out_shape, device=device, dtype=torch.float32)

        lp = last_poi.long().clamp(min=0, max=self.n_pois)
        idx = self.phi_idx[lp].to(device)
        val = self.phi_val[lp].to(device)

        B, P = out_shape
        phi = torch.zeros((B, P), device=device, dtype=torch.float32)

        mask = idx >= 0
        if mask.any():
            idx2 = idx.masked_fill(~mask, 0)
            val2 = val * mask.float()
            phi.scatter_add_(1, idx2, val2)
        return phi

    def score_all_pois(self, batch, mode: str = "full", lambda_global: float = 1.0):
        user_vec = self.get_user_vector(batch)
        all_poi_emb = self.poi_emb(self.all_poi_ids)
        y_m = torch.matmul(user_vec, all_poi_emb.t())

        last_poi = batch.get("last_poi", None)
        if last_poi is None:
            seq = batch["seq_pois"]
            mask = (seq != 0)
            last_idx = (mask.long().sum(dim=1) - 1).clamp(min=0)
            last_poi = seq.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        phi = self._phi_from_last_poi(last_poi, y_m.shape, y_m.device)
        phi = phi.clamp(min=-5.0, max=5.0)
        eta_phi = F.softplus(self.raw_eta_phi)
        y_phi = eta_phi * phi

        if mode == "drop_all":
            return y_m + y_phi

        lp, lg = self.time_bias_components(batch)

        if mode == "drop_global":
            return y_m + self.gamma * lp + y_phi

        if mode == "schemeB":
            return y_m - float(lambda_global) * self.gamma * lg + y_phi

        if mode == "gatedB":
            lam = self.lambda_gate(batch)
            return y_m + self.gamma * lp - (float(lambda_global) * lam) * self.gamma * lg + y_phi

        return y_m + self.gamma * (lp + lg) + y_phi

    def forward(self, batch, train_mode: str = "full", lambda_global: float = 1.0):
        scores = self.score_all_pois(batch, mode=train_mode, lambda_global=lambda_global)
        target_idx = batch["target_poi"] - 1
        loss_main = F.cross_entropy(scores, target_idx)

        if self.alpha > 0:
            lp, lg = self.time_bias_components(batch)
            scores_t = self.gamma * (lp + lg)
            loss_t = F.cross_entropy(scores_t, target_idx)
            loss = loss_main + self.alpha * loss_t
            return loss, loss_main.detach(), loss_t.detach()

        return loss_main, loss_main.detach(), torch.tensor(0.0, device=scores.device)
