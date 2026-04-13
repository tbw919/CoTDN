import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from utils.time_features import (
    to_slot12_from_hour_weekday_np,
    slot12_labels,
)


def _entropy_from_ids(ids_1d: np.ndarray) -> float:
    if ids_1d.size == 0:
        return float("nan")
    ids_1d = ids_1d[ids_1d != 0]
    if ids_1d.size == 0:
        return float("nan")
    _, cnt = np.unique(ids_1d, return_counts=True)
    p = cnt.astype(np.float64) / cnt.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p + 1e-12) - np.log(m + 1e-12)))
    kl_qm = np.sum(q * (np.log(q + 1e-12) - np.log(m + 1e-12)))
    return float(0.5 * (kl_pm + kl_qm))


@torch.no_grad()
def evaluate_template_metrics(model, dataloader, device,
                              mode: str, topk: int = 50, lambda_global: float = 1.0,
                              export_csv: Optional[str] = None) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()

    entropies: List[float] = []
    slot_cat_counts = {s: {} for s in range(12)}
    slot_top1_counts = {s: {} for s in range(12)}
    global_counts = {}

    rows_slot = []

    for batch in tqdm(dataloader, desc=f"Template[{mode}]", leave=False):
        if batch is None:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}

        scores = model.score_all_pois(batch, mode=mode, lambda_global=lambda_global)
        top = torch.topk(scores, k=topk, dim=1).indices
        top1 = top[:, 0]

        poi_ids_top = model.all_poi_ids[top]
        poi_ids_top1 = model.all_poi_ids[top1]

        cats_top = model.poi_cat_ids[poi_ids_top].detach().cpu().numpy().astype(np.int32)
        cats_top1 = model.poi_cat_ids[poi_ids_top1].detach().cpu().numpy().astype(np.int32)

        cur_a = batch["cur_time_feat"][:, 0].detach().cpu().numpy().astype(np.int32)
        cur_b = batch["cur_time_feat"][:, 1].detach().cpu().numpy().astype(np.int32)

        if model.time_mode in ("hour_weekday", "hour_only"):
            slot12 = to_slot12_from_hour_weekday_np(cur_a, cur_b)
        else:
            slot12 = np.clip(cur_a, 0, 11).astype(np.int16)

        B = cats_top.shape[0]
        for i in range(B):
            entropies.append(_entropy_from_ids(cats_top[i]))
            s = int(slot12[i])

            for c in cats_top[i]:
                c = int(c)
                if c == 0:
                    continue
                slot_cat_counts[s][c] = slot_cat_counts[s].get(c, 0) + 1
                global_counts[c] = global_counts.get(c, 0) + 1

            c1 = int(cats_top1[i])
            if c1 != 0:
                slot_top1_counts[s][c1] = slot_top1_counts[s].get(c1, 0) + 1

    all_cats = sorted(global_counts.keys())
    if len(all_cats) == 0:
        summary = {
            "T1_entropy_mean": float("nan"),
            "T2_slot_L1_mean": float("nan"),
            "T2_slot_JS_mean": float("nan"),
            "T3_top1_conc_mean": float("nan"),
        }
        return summary, pd.DataFrame()

    g_cnt = np.array([global_counts[c] for c in all_cats], dtype=np.float64)
    g_p = g_cnt / max(1.0, g_cnt.sum())

    l1_list, js_list, top1_conc_list = [], [], []

    for s in range(12):
        sc = slot_cat_counts[s]
        if sum(sc.values()) == 0:
            continue

        s_cnt = np.array([sc.get(c, 0) for c in all_cats], dtype=np.float64)
        s_p = s_cnt / max(1.0, s_cnt.sum())

        l1 = float(np.sum(np.abs(s_p - g_p)))
        js = _js_divergence(s_p, g_p)

        l1_list.append(l1)
        js_list.append(js)

        t1 = slot_top1_counts[s]
        conc = float("nan")
        if sum(t1.values()) > 0:
            conc = max(t1.values()) / sum(t1.values())
            top1_conc_list.append(float(conc))

        rows_slot.append({
            "slot12": s,
            "slot_label": slot12_labels()[s],
            "L1_to_global": l1,
            "JS_to_global": js,
            "top1_concentration": conc,
            "slot_topk_items": int(sum(sc.values())),
            "slot_top1_items": int(sum(t1.values())),
        })

    slot_df = pd.DataFrame(rows_slot).sort_values("slot12")

    summary = {
        "T1_entropy_mean": float(np.nanmean(np.array(entropies, dtype=np.float64))),
        "T2_slot_L1_mean": float(np.nanmean(np.array(l1_list, dtype=np.float64))) if len(l1_list) else float("nan"),
        "T2_slot_JS_mean": float(np.nanmean(np.array(js_list, dtype=np.float64))) if len(js_list) else float("nan"),
        "T3_top1_conc_mean": float(np.nanmean(np.array(top1_conc_list, dtype=np.float64))) if len(top1_conc_list) else float("nan"),
    }

    if export_csv:
        import os
        os.makedirs(os.path.dirname(export_csv) or ".", exist_ok=True)
        slot_df.to_csv(export_csv, index=False)

    return summary, slot_df
