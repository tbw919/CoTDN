from typing import List
import numpy as np
import torch


_BINS = [0, 6, 10, 14, 17, 21, 24]


def hour_to_time_bin_np(hours: np.ndarray) -> np.ndarray:
    edges = np.array(_BINS)
    idx = np.digitize(hours, edges, right=False) - 1
    idx = np.clip(idx, 0, 5)
    return idx.astype(np.int16)


def weekday_to_day_type_np(weekday: np.ndarray) -> np.ndarray:
    return np.isin(weekday, [5, 6]).astype(np.int16)


def to_slot12_from_hour_weekday_np(hour: np.ndarray, weekday: np.ndarray) -> np.ndarray:
    tb = hour_to_time_bin_np(hour)
    dt = weekday_to_day_type_np(weekday)
    return (dt * 6 + tb).astype(np.int16)


def slot12_labels() -> List[str]:
    bin_names = ["0-6", "6-10", "10-14", "14-17", "17-21", "21-24"]
    out = []
    for dt, prefix in [(0, "WD"), (1, "WE")]:
        for i, bn in enumerate(bin_names):
            out.append(f"{prefix}_{i}({bn})")
    return out


def weekday_to_daytype_torch(weekday: torch.Tensor) -> torch.Tensor:
    return ((weekday == 5) | (weekday == 6)).long()


def hour_to_period4_torch(hour: torch.Tensor) -> torch.Tensor:
    return torch.clamp((hour // 6), 0, 3).long()


def slot_to_period_torch(slot: torch.Tensor, time_slots: int, n_periods: int) -> torch.Tensor:
    if time_slots <= 0:
        raise ValueError("time_slots must be > 0")
    p = (slot.long() * int(n_periods)) // int(time_slots)
    return torch.clamp(p, 0, int(n_periods) - 1).long()
