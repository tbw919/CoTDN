import gc
from typing import Dict

import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    out = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch])
    return out


class CoTDNDataset(Dataset):
    """
    Required columns:
      user_id, poi_id, cat_id, lat, lon, log_dist, time_index
    Time columns (auto):
      prefer time_slot if present; else hour+weekday; else hour_only

    NEW outputs:
      - last_poi: last POI id in seq (for Φ)
      - cur_slot: current slot/hour id (for factorized gate)
      - cur_daytype: weekday/weekend (0/1)
      - cur_period: period id (0..n_periods-1)
    """
    def __init__(self, df: pd.DataFrame, seq_len=50, hist_len=100,
                 time_mode="auto", time_slots=12, n_periods=4, mode="train"):
        self.mode = mode
        self.seq_len = int(seq_len)
        self.hist_len = int(hist_len)
        self.time_mode = time_mode
        self.time_slots = int(time_slots)
        self.n_periods = int(n_periods)

        need = ["user_id", "poi_id", "cat_id", "lat", "lon", "log_dist", "time_index"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"[{mode}] missing required columns: {missing}")

        has_hour = ("hour" in df.columns)
        has_weekday = ("weekday" in df.columns)
        has_slot = ("time_slot" in df.columns)

        if time_mode == "auto":
            if has_slot:
                self.time_mode = "time_slot"
            elif has_hour and has_weekday:
                self.time_mode = "hour_weekday"
            elif has_hour:
                self.time_mode = "hour_only"
            else:
                raise ValueError(
                    f"[{mode}] cannot infer time fields. Need time_slot or (hour+weekday). "
                    f"Columns={list(df.columns)[:50]}"
                )
        else:
            if time_mode == "hour_weekday" and not (has_hour and has_weekday):
                raise ValueError(f"[{mode}] time_mode=hour_weekday but hour/weekday not found.")
            if time_mode == "time_slot" and not has_slot:
                raise ValueError(f"[{mode}] time_mode=time_slot but time_slot not found.")
            if time_mode == "hour_only" and not has_hour:
                raise ValueError(f"[{mode}] time_mode=hour_only but hour not found.")

        df = df.sort_values(["user_id", "time_index"]).reset_index(drop=True)

        self.user_data: Dict[int, list] = {}
        print(f"[data] building {mode} dataset (time_mode={self.time_mode}, n_periods={self.n_periods}) .")
        for uid, g in tqdm(df.groupby("user_id"), desc=f"users({mode})"):
            recs = []
            for _, row in g.iterrows():
                r = {
                    "user_id": int(row["user_id"]),
                    "poi_id": int(row["poi_id"]),
                    "cat_id": int(row["cat_id"]),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "log_dist": float(row["log_dist"]),
                    "time_index": int(row["time_index"]),
                }
                if self.time_mode == "hour_weekday":
                    r["hour"] = int(row["hour"])
                    r["weekday"] = int(row["weekday"])
                elif self.time_mode == "hour_only":
                    r["hour"] = int(row["hour"])
                    r["weekday"] = 0
                else:
                    r["time_slot"] = int(row["time_slot"])
                    r["weekday"] = int(row["weekday"]) if ("weekday" in df.columns) else 0
                recs.append(r)
            self.user_data[int(uid)] = recs

        self.samples = []
        for uid, recs in self.user_data.items():
            for i in range(1, len(recs)):
                self.samples.append((uid, i))

        print(f"[data] {mode}: samples={len(self.samples)}, users={len(self.user_data)}")
        del df
        gc.collect()

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _pad(vals, pad_val, max_len):
        if len(vals) < max_len:
            return [pad_val] * (max_len - len(vals)) + vals
        return vals[-max_len:]

    def __getitem__(self, idx):
        uid, pos = self.samples[idx]
        recs = self.user_data[uid]
        target = recs[pos]

        hist_start = max(0, pos - self.hist_len)
        hist_recs = recs[hist_start:pos]
        seq_recs = hist_recs[-self.seq_len:]

        last_poi = int(seq_recs[-1]["poi_id"]) if len(seq_recs) else 0

        seq_pois = self._pad([r["poi_id"] for r in seq_recs], 0, self.seq_len)
        seq_cats = self._pad([r["cat_id"] for r in seq_recs], 0, self.seq_len)
        seq_lats = self._pad([r["lat"] for r in seq_recs], 0.0, self.seq_len)
        seq_lons = self._pad([r["lon"] for r in seq_recs], 0.0, self.seq_len)
        seq_dists = self._pad([r["log_dist"] for r in seq_recs], 0.0, self.seq_len)

        hist_pois = self._pad([r["poi_id"] for r in hist_recs], 0, self.hist_len)
        rel_time = self._pad([target["time_index"] - r["time_index"] for r in hist_recs], 0.0, self.hist_len)

        if self.time_mode == "hour_weekday":
            seq_ta = self._pad([r["hour"] for r in seq_recs], 0, self.seq_len)
            seq_tb = self._pad([r["weekday"] for r in seq_recs], 0, self.seq_len)
            cur_time = torch.tensor([int(target["hour"]), int(target["weekday"])], dtype=torch.long)
            cur_slot = int(target["hour"])
            cur_weekday = int(target["weekday"])
            cur_daytype = 1 if cur_weekday in (5, 6) else 0
            cur_period = int(cur_slot // 6)
        elif self.time_mode == "hour_only":
            seq_ta = self._pad([r["hour"] for r in seq_recs], 0, self.seq_len)
            seq_tb = self._pad([0 for _ in seq_recs], 0, self.seq_len)
            cur_time = torch.tensor([int(target["hour"]), 0], dtype=torch.long)
            cur_slot = int(target["hour"])
            cur_weekday = 0
            cur_daytype = 0
            cur_period = int(cur_slot // 6)
        else:
            seq_ta = self._pad([r["time_slot"] for r in seq_recs], 0, self.seq_len)
            seq_tb = self._pad([r["weekday"] for r in seq_recs], 0, self.seq_len)
            cur_time = torch.tensor([int(target["time_slot"]), int(target["weekday"])], dtype=torch.long)
            cur_slot = int(target["time_slot"])
            cur_weekday = int(target["weekday"])
            cur_daytype = 1 if cur_weekday in (5, 6) else 0
            cur_period = int((cur_slot * self.n_periods) // max(1, self.time_slots))
            cur_period = max(0, min(self.n_periods - 1, cur_period))

        return {
            "user": torch.tensor(uid, dtype=torch.long),
            "seq_pois": torch.tensor(seq_pois, dtype=torch.long),
            "seq_cats": torch.tensor(seq_cats, dtype=torch.long),
            "seq_time_a": torch.tensor(seq_ta, dtype=torch.long),
            "seq_time_b": torch.tensor(seq_tb, dtype=torch.long),
            "seq_lats": torch.tensor(seq_lats, dtype=torch.float32),
            "seq_lons": torch.tensor(seq_lons, dtype=torch.float32),
            "seq_dists": torch.tensor(seq_dists, dtype=torch.float32),
            "cur_time_feat": cur_time,
            "hist_pois": torch.tensor(hist_pois, dtype=torch.long),
            "rel_time": torch.tensor(rel_time, dtype=torch.float32),
            "target_poi": torch.tensor(target["poi_id"], dtype=torch.long),
            "last_poi": torch.tensor(last_poi, dtype=torch.long),
            "cur_slot": torch.tensor(cur_slot, dtype=torch.long),
            "cur_daytype": torch.tensor(cur_daytype, dtype=torch.long),
            "cur_period": torch.tensor(cur_period, dtype=torch.long),
        }
