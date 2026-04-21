import numpy as np
from typing import List, Tuple


def compute_wm_metrics(watermark_bits: np.ndarray,
                       recovered_bits: np.ndarray) -> dict:
    """
    Compute watermark recovery accuracy metrics (shared by all runners).

    Args:
        watermark_bits: ground truth, shape (N,), values 0/1
        recovered_bits: extracted,    shape (N,), values 0/1
        Both arrays must have the same length N.

    Returns dict with keys:
        point_total_bits    int    total bit count (= N)
        point_matched_bits  int    number of correctly recovered bits
        ber                 float  bit error rate in [0, 1]
        nc                  float  normalized correlation in [0, 1]
        wm_accuracy_pct     float  percentage accuracy = matched/total * 100
    """
    wf = np.asarray(watermark_bits, dtype=np.int8)
    ef = np.asarray(recovered_bits, dtype=np.int8)

    total   = len(wf)
    matched = int(np.sum(ef == wf))
    ber     = round(1.0 - matched / total, 8)

    wf_f  = wf.astype(float)
    ef_f  = ef.astype(float)
    denom = np.linalg.norm(wf_f) * np.linalg.norm(ef_f)
    nc    = round(float(np.dot(wf_f, ef_f) / denom), 8) if denom > 0 else 0.0

    return {
        'point_total_bits':   total,
        'point_matched_bits': matched,
        'ber':                ber,
        'nc':                 nc,
        'wm_accuracy_pct':    round(matched / total * 100, 4),
    }


def calc_rmse(original_coords: List[Tuple[float, float]],
              modified_coords: List[Tuple[float, float]]) -> float:
    """Compute RMSE between two equal-length coordinate lists."""
    if not original_coords or not modified_coords:
        return 0.0
    n = min(len(original_coords), len(modified_coords))
    orig = np.array(original_coords[:n])
    mod = np.array(modified_coords[:n])
    diffs = orig - mod
    return float(np.sqrt(np.mean(diffs ** 2)))


def calc_max_error(original_coords: List[Tuple[float, float]],
                   modified_coords: List[Tuple[float, float]]) -> float:
    """Compute maximum per-vertex displacement between two coordinate lists."""
    if not original_coords or not modified_coords:
        return 0.0
    n = min(len(original_coords), len(modified_coords))
    orig = np.array(original_coords[:n])
    mod = np.array(modified_coords[:n])
    distances = np.sqrt(np.sum((orig - mod) ** 2, axis=1))
    return float(np.max(distances))


def calc_ber(original_bits: List[int], extracted_bits: List[int]) -> float:
    """
    Compute bit error rate (BER) between two equal-length 0/1 lists.
    Returns BER as a percentage (0–100).
    """
    if not original_bits or not extracted_bits:
        return 0.0
    n = min(len(original_bits), len(extracted_bits))
    errors = sum(1 for a, b in zip(original_bits[:n], extracted_bits[:n]) if a != b)
    return float(errors / n * 100)


def calc_nc(original_bits: List[int], extracted_bits: List[int]) -> float:
    """Compute normalized correlation coefficient NC (1.0 = perfect match)."""
    if not original_bits or not extracted_bits:
        return 0.0
    n = min(len(original_bits), len(extracted_bits))
    orig = np.array(original_bits[:n], dtype=float)
    ext = np.array(extracted_bits[:n], dtype=float)
    denom = np.sqrt(np.sum(orig ** 2) * np.sum(ext ** 2))
    if denom == 0:
        return 0.0
    return float(np.dot(orig, ext) / denom)
