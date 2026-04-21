# extract_utils.py
# Extraction utilities: watermark extraction and coordinate recovery

import math
import numpy as np
from typing import Tuple, Optional
from utils.geom_utils import (
    compute_polar_coords, polar_to_cartesian,
    get_cell_big_index, get_cell_big_center,
    get_cell_small_index, get_cell_small_center,
    should_embed_point, restore_offset_linear,
    get_cell_indices_from_polar, get_cell_small_center_fixed
)
from config import DEBUG
from utils.geom_utils import normalize_angle
from utils.watermark_utils import hash_to_group_index
import logging


# ==========================================
# Core extraction function
# ==========================================

def extract_watermark(A: Tuple[float, float],
                      B: Tuple[float, float],
                      C: Tuple[float, float],
                      D_prime: Tuple[float, float],
                      params,
                      i: int = -1) -> Tuple[Optional[int], Optional[Tuple[float, float]], str]:
    """
    Extract the watermark from embedded point D' and recover the original coordinate D.

    Extraction steps:
        1. Compute polar coordinates (phi', rho') of D'.
        2. Determine all four cell indices via get_cell_indices_from_polar.
        3. Compute coarse-cell center (phi_big_center, rho_big_center).
        4. Read watermark: W = j_small * n_phi + i_small.
        5. Compute fine-cell center (phi_small_center, rho_small_center).
        6. Restore the offset: phi_offset, rho_offset = restore_offset_linear(...).
        7. Recover D: phi_D = phi_big_center + phi_offset; rho_D = rho_big_center + rho_offset.
        8. Convert (phi_D, rho_D) back to Cartesian coordinates.

    Args:
        A, B, C: Reference triplet vertices (from the embedded shapefile).
        D_prime: Embedded point.
        params: WatermarkParams object.
        i: Vertex index (for debug logging only).

    Returns:
        (watermark_value, D_recovered, message).
        Both outputs are None on failure.
    """
    phi_D_prime, rho_D_prime = compute_polar_coords(A, B, C, D_prime, params)
    if phi_D_prime is None:
        return None, None, "Polar coordinate computation failed (degenerate case)"

    if DEBUG:
        logging.debug(f"\n{'='*35} Vertex {i} {'='*35}")
        logging.debug("  [Extraction]")

    i_small, j_small, i_big, j_big = get_cell_indices_from_polar(phi_D_prime, rho_D_prime, params)

    phi_big_center, rho_big_center = get_cell_big_center(i_big, j_big, params)

    watermark_value = j_small * params.n_phi + i_small
    watermark_value = min(watermark_value, 255)

    if DEBUG:
        logging.debug(f"  D' fine cell: ({i_small}, {j_small}), coarse cell: ({i_big}, {j_big})")
        logging.debug(f"  extracted watermark: {watermark_value}")

    phi_small_center, rho_small_center = get_cell_small_center_fixed(
        i_small, j_small, i_big, j_big, params
    )

    phi_offset, rho_offset = restore_offset_linear(
        phi_D_prime, rho_D_prime, phi_small_center, rho_small_center, params
    )

    if DEBUG:
        logging.debug(f"  phi offset (D' - fine center): {math.degrees(phi_D_prime - phi_small_center):.6f} deg")
        logging.debug(f"  phi offset (restored):         {math.degrees(phi_offset):.6f} deg")
        logging.debug(f"  rho offset (D' - fine center): {rho_D_prime - rho_small_center:.10e}")
        logging.debug(f"  rho offset (restored):         {rho_offset:.10e}")

    phi_D = phi_big_center + phi_offset
    rho_D = rho_big_center + rho_offset

    BA_vec = np.array(A) - np.array(B)
    BC_vec = np.array(C) - np.array(B)
    L_ref = np.linalg.norm(BC_vec)

    D_recovered = polar_to_cartesian(B, BA_vec, L_ref, phi_D, rho_D)

    if DEBUG:
        delta_x = D_recovered[0] - D_prime[0]
        delta_y = D_recovered[1] - D_prime[1]
        distance = math.sqrt(delta_x**2 + delta_y**2)
        logging.debug(f"  D recovered: ({D_recovered[0]:.10e}, {D_recovered[1]:.10e})")
        logging.debug(f"  displacement from D': dx={delta_x:.10e}, dy={delta_y:.10e}, dist={distance:.10e}")
        logging.debug(f"{'-'*70}")

    return watermark_value, D_recovered, "Extraction successful"


# ==========================================
# Batch extraction
# ==========================================

def extract_geometry_watermark(embedded_coords: list, params) -> Tuple[list, list, dict, list]:
    """
    Extract watermarks and recover coordinates for all eligible vertices in a geometry part.

    The first 3 vertices are kept unchanged (reference triplet).
    Extraction begins at vertex index 3.

    Only vertices that originally met the embedding preconditions are processed.

    Args:
        embedded_coords: Vertex list from the watermarked shapefile.
        params: WatermarkParams object.

    Returns:
        (recovered_coords, watermark_bits, stats, watermark_metadata)

        recovered_coords  : Restored coordinate list.
        watermark_bits    : Extracted watermark values for successfully processed vertices.
        stats             : Dict with keys 'total', 'extracted', 'skipped'.
        watermark_metadata: List of dicts per extracted vertex with keys:
            'point_idx', 'original_coord', 'embedded_coord',
            'watermark_value', 'group_idx', 'i_big', 'j_big'.
    """
    if len(embedded_coords) < 4:
        return embedded_coords, [], {
            "total": len(embedded_coords),
            "extracted": 0,
            "skipped": len(embedded_coords)
        }, []

    recovered_coords = embedded_coords[:3]
    watermark_bits = []
    watermark_metadata = []
    extract_count = 0
    skip_count = 0

    for i in range(3, len(embedded_coords)):
        A = embedded_coords[i - 3]
        B = embedded_coords[i - 2]
        C = embedded_coords[i - 1]
        D_prime = embedded_coords[i]

        phi_D_prime, rho_D_prime = compute_polar_coords(A, B, C, D_prime, params)
        if phi_D_prime is None:
            recovered_coords.append(D_prime)
            skip_count += 1
            continue

        if not (params.rho_min <= rho_D_prime < params.rho_max):
            recovered_coords.append(D_prime)
            skip_count += 1
            continue

        i_big, j_big = get_cell_big_index(phi_D_prime, rho_D_prime, params)
        phi_big_center, rho_big_center = get_cell_big_center(i_big, j_big, params)

        if not should_embed_point(A, B, C, phi_big_center, rho_big_center, params):
            recovered_coords.append(D_prime)
            skip_count += 1
            continue

        watermark_value, D_recovered, msg = extract_watermark(A, B, C, D_prime, params, i=i)

        if D_recovered is None:
            recovered_coords.append(D_prime)
            skip_count += 1
        else:
            recovered_coords.append(D_recovered)
            watermark_bits.append(watermark_value)

            group_idx = hash_to_group_index(i_big, j_big)
            watermark_metadata.append({
                'point_idx': i,
                'original_coord': D_recovered,
                'embedded_coord': D_prime,
                'watermark_value': watermark_value,
                'group_idx': group_idx,
                'i_big': i_big,
                'j_big': j_big
            })
            extract_count += 1

    stats = {
        "total": len(embedded_coords),
        "extracted": extract_count,
        "skipped": skip_count + 3  # include the 3 reference vertices
    }
    return recovered_coords, watermark_bits, stats, watermark_metadata


# ==========================================
# Consistency check
# ==========================================

def check_watermark_consistency(embedded_bits: list, extracted_bits: list) -> dict:
    """
    Compare embedded and extracted watermark value lists.

    Returns:
        Dict with keys 'total', 'correct', 'error_rate', 'accuracy'.
    """
    if len(embedded_bits) != len(extracted_bits):
        print(f"[Warning] Length mismatch: {len(embedded_bits)} embedded vs {len(extracted_bits)} extracted")
        min_len = min(len(embedded_bits), len(extracted_bits))
        embedded_bits = embedded_bits[:min_len]
        extracted_bits = extracted_bits[:min_len]

    if not embedded_bits:
        return {"total": 0, "correct": 0, "error_rate": 0.0, "accuracy": 0.0}

    correct_count = sum(1 for e, x in zip(embedded_bits, extracted_bits) if e == x)
    total_count = len(embedded_bits)
    accuracy = correct_count / total_count
    return {
        "total": total_count,
        "correct": correct_count,
        "error_rate": 1.0 - accuracy,
        "accuracy": accuracy
    }


# ==========================================
# Recovery error statistics
# ==========================================

def calculate_recovery_errors(original_coords: list, recovered_coords: list) -> dict:
    """
    Compute per-vertex displacement statistics between original and recovered coordinates.

    Returns:
        Dict with keys 'max_error', 'min_error', 'mean_error', 'rmse', 'errors'.
    """
    if len(original_coords) != len(recovered_coords):
        print(f"[Warning] Coordinate count mismatch: {len(original_coords)} vs {len(recovered_coords)}")
        min_len = min(len(original_coords), len(recovered_coords))
        original_coords = original_coords[:min_len]
        recovered_coords = recovered_coords[:min_len]

    errors = [math.sqrt((r[0]-o[0])**2 + (r[1]-o[1])**2)
              for o, r in zip(original_coords, recovered_coords)]

    if not errors:
        return {"max_error": 0.0, "min_error": 0.0, "mean_error": 0.0, "rmse": 0.0, "errors": []}

    max_error = max(errors)
    min_error = min((e for e in errors if e > 0), default=0.0)
    mean_error = sum(errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))

    return {
        "max_error": max_error,
        "min_error": min_error,
        "mean_error": mean_error,
        "rmse": rmse,
        "errors": errors
    }
