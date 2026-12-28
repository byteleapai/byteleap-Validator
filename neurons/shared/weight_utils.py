"""Weight conversion compatible with the subnet weight emission format."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


def convert_weights_and_uids_for_emit(uids: Iterable[int], weights: Iterable[float]) -> Tuple[list[int], list[int]]:
    values = np.asarray(list(weights), dtype=np.float64)
    ids = np.asarray(list(uids), dtype=np.int64)
    if values.size != ids.size:
        raise ValueError("weights and uids must have equal length")
    if values.size == 0:
        return [], []
    if np.any(ids < 0) or np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid UID or weight")
    # SDK 10 scales by the largest score and omits targets rounded to zero.
    maximum = float(values.max())
    if maximum == 0:
        return [], []
    scaled = np.rint(values / maximum * 65535.0).astype(np.int64)
    keep = scaled > 0
    return ids[keep].tolist(), scaled[keep].tolist()


def process_weights_for_netuid(uids, weights, netuid=None, subtensor=None, metagraph=None):
    """Prepare finite, non-negative weights for SDK 11 weight emission."""
    uid_list = [int(uid) for uid in list(uids)]
    values = np.asarray(list(weights), dtype=np.float64)
    if len(uid_list) != values.size:
        raise ValueError("uids and weights must have equal length")
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    mask = values > 0
    selected_uids = [uid for uid, keep in zip(uid_list, mask) if keep]
    selected = values[mask]
    total = float(selected.sum())
    if total <= 0:
        return [], []
    return selected_uids, (selected / total).tolist()
