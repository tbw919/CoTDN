import os
from typing import List
import pandas as pd
import torch


def build_poi_cat_ids(data_dir: str, n_pois: int) -> torch.Tensor:
    poi_cat = torch.zeros(n_pois + 1, dtype=torch.long)
    meta_path = os.path.join(data_dir, "poi_meta.parquet")
    if os.path.exists(meta_path):
        pm = pd.read_parquet(meta_path)
        pm = pm[["poi_id", "cat_id"]].copy()
        pm["poi_id"] = pm["poi_id"].astype(int)
        pm["cat_id"] = pm["cat_id"].astype(int)
        pm = pm.drop_duplicates(subset=["poi_id"], keep="first")

        bad = pm[(pm["poi_id"] < 1) | (pm["poi_id"] > n_pois)]
        if len(bad) > 0:
            raise ValueError(f"poi_meta contains poi_id out of range 1..{n_pois}. Example:\n{bad.head()}")

        poi_cat[torch.tensor(pm["poi_id"].values, dtype=torch.long)] = torch.tensor(pm["cat_id"].values, dtype=torch.long)
        print(f"[poi_meta] loaded mapping from {meta_path} (rows={len(pm)}).")
        return poi_cat

    print("[poi_meta] WARNING: poi_meta.parquet not found. Falling back to mode mapping from interactions.")
    dfs = []
    for fn in ("train.parquet", "val.parquet", "test.parquet"):
        p = os.path.join(data_dir, fn)
        if os.path.exists(p):
            dfs.append(pd.read_parquet(p, columns=["poi_id", "cat_id"]))
    if not dfs:
        raise FileNotFoundError("No train/val/test parquet found to infer poi->cat mapping.")
    all_df = pd.concat(dfs, ignore_index=True)

    freq = (
        all_df.groupby(["poi_id", "cat_id"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["poi_id", "cnt", "cat_id"], ascending=[True, False, True])
    )
    chosen = freq.drop_duplicates(subset=["poi_id"])[["poi_id", "cat_id"]]
    chosen["poi_id"] = chosen["poi_id"].astype(int)
    chosen["cat_id"] = chosen["cat_id"].astype(int)
    poi_cat[torch.tensor(chosen["poi_id"].values, dtype=torch.long)] = torch.tensor(chosen["cat_id"].values, dtype=torch.long)
    return poi_cat


def parse_float_list(s: str) -> List[float]:
    s = (s or "").strip()
    if not s:
        return []
    return [float(x.strip()) for x in s.split(",") if x.strip()]
