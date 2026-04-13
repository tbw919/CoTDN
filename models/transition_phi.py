from typing import Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def build_transition_phi_topk(
    train_df: pd.DataFrame,
    n_pois: int,
    topk: int = 200,
    smoothing: float = 1e-6,
    use_log: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build sparse top-K outgoing transition prior Φ from train interactions.
    """
    need = ["user_id", "poi_id", "time_index"]
    for c in need:
        if c not in train_df.columns:
            raise ValueError(f"train_df missing column: {c}")

    df = train_df.sort_values(["user_id", "time_index"]).reset_index(drop=True)
    next_poi = df.groupby("user_id")["poi_id"].shift(-1)

    src = df["poi_id"].astype(np.int64).values
    dst = next_poi.to_numpy()

    mask = ~pd.isna(dst)
    src = src[mask]
    dst = dst[mask].astype(np.int64)

    valid = (src >= 1) & (src <= n_pois) & (dst >= 1) & (dst <= n_pois)
    src = src[valid]
    dst = dst[valid]

    if src.size == 0:
        print("[phi] WARNING: no transitions found; returning empty Φ.")
        phi_idx = torch.full((n_pois + 1, topk), -1, dtype=torch.long)
        phi_val = torch.zeros((n_pois + 1, topk), dtype=torch.float32)
        return phi_idx, phi_val

    order = np.lexsort((dst, src))
    src_s = src[order]
    dst_s = dst[order]

    same = (src_s[1:] == src_s[:-1]) & (dst_s[1:] == dst_s[:-1])
    run_ends = np.where(~same)[0] + 1
    run_starts = np.concatenate(([0], run_ends))
    run_ends = np.concatenate((run_ends, [src_s.size]))
    counts = run_ends - run_starts
    uniq_src = src_s[run_starts]
    uniq_dst = dst_s[run_starts]

    phi_idx = torch.full((n_pois + 1, topk), -1, dtype=torch.long)
    phi_val = torch.zeros((n_pois + 1, topk), dtype=torch.float32)

    src_change = np.where(uniq_src[1:] != uniq_src[:-1])[0] + 1
    starts = np.concatenate(([0], src_change))
    ends = np.concatenate((src_change, [uniq_src.size]))

    for st, ed in tqdm(zip(starts, ends), total=len(starts), desc="[phi] build topK", leave=False):
        s = int(uniq_src[st])
        d = uniq_dst[st:ed]
        c = counts[st:ed].astype(np.float64)

        if c.size > topk:
            top_idx = np.argpartition(-c, topk - 1)[:topk]
            top_idx = top_idx[np.argsort(-c[top_idx])]
        else:
            top_idx = np.argsort(-c)

        d_top = d[top_idx].astype(np.int64)
        c_top = c[top_idx]

        denom = float(c.sum() + smoothing * n_pois)
        p = (c_top + smoothing) / denom

        if use_log:
            v = np.log(p * n_pois + 1e-12).astype(np.float32)
        else:
            v = p.astype(np.float32)

        idx0 = (d_top - 1).astype(np.int64)
        k = idx0.size
        phi_idx[s, :k] = torch.from_numpy(idx0)
        phi_val[s, :k] = torch.from_numpy(v)

    print(f"[phi] built Φ topK: topk={topk}, smoothing={smoothing}, use_log={use_log}, sources(with edges)={len(starts)}")
    return phi_idx, phi_val
