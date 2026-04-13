from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from utils.time_features import (
    to_slot12_from_hour_weekday_np,
    slot12_labels,
)


@torch.no_grad()
def evaluate_gate_stats(model, dataloader, device,
                        export_csv: Optional[str] = None) -> Dict[str, float]:
    model.eval()
    vals = []
    slot_vals = {s: [] for s in range(12)}

    for batch in tqdm(dataloader, desc="GateStats", leave=False):
        if batch is None:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        lam = model.lambda_gate(batch).squeeze(1).detach().cpu().numpy()
        vals.append(lam)

        cur_a = batch["cur_time_feat"][:, 0].detach().cpu().numpy().astype(np.int32)
        cur_b = batch["cur_time_feat"][:, 1].detach().cpu().numpy().astype(np.int32)
        if model.time_mode in ("hour_weekday", "hour_only"):
            slot12 = to_slot12_from_hour_weekday_np(cur_a, cur_b)
        else:
            slot12 = np.clip(cur_a, 0, 11).astype(np.int16)

        for i in range(len(lam)):
            slot_vals[int(slot12[i])].append(float(lam[i]))

    if len(vals) == 0:
        return {"lambda_mean": float("nan"), "lambda_std": float("nan")}

    allv = np.concatenate(vals, axis=0)
    out = {"lambda_mean": float(allv.mean()), "lambda_std": float(allv.std())}

    rows = []
    for s in range(12):
        if len(slot_vals[s]) == 0:
            continue
        a = np.array(slot_vals[s], dtype=np.float64)
        rows.append({
            "slot12": s,
            "slot_label": slot12_labels()[s],
            "lambda_mean": float(a.mean()),
            "lambda_std": float(a.std()),
            "n": int(a.size),
        })

    if export_csv and rows:
        import os
        df = pd.DataFrame(rows).sort_values("slot12")
        os.makedirs(os.path.dirname(export_csv) or ".", exist_ok=True)
        df.to_csv(export_csv, index=False)

    return out
