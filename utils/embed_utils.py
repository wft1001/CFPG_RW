# embed_utils.py
# Embedding utilities: offset scaling and watermark embedding

import math
import numpy as np
from typing import Tuple, Optional
from utils.watermark_utils import get_watermark_value, hash_to_group_index
from utils.geom_utils import (
    compute_polar_coords, polar_to_cartesian,
    get_cell_big_index, get_cell_big_center,
    get_cell_small_center, scale_offset_linear,
    get_cell_indices_from_polar, get_cell_small_center_fixed
)
from utils.geom_utils import should_embed_point, normalize_angle
from config import DEBUG
import logging


# ==========================================
# Core embedding function
# ==========================================

def embed_watermark(A: Tuple[float, float],
                    B: Tuple[float, float],
                    C: Tuple[float, float],
                    D: Tuple[float, float],
                    watermark_value: int,
                    params) -> Tuple[Optional[Tuple[float, float]], str]:
    """
    Embed a watermark at point D and return the shifted point D'.

    Embedding steps:
        1. Compute polar coordinates (phi_D, rho_D) of D in the ABC frame.
        2. Determine the coarse-cell index (i_big, j_big) of D.
        3. Compute the coarse-cell center (phi_big_center, rho_big_center).
        4. Decode target fine-cell indices from watermark_value:
               i_small_target = watermark_value % n_phi
               j_small_target = watermark_value // n_phi
        5. Compute the target fine-cell center (phi_small_center, rho_small_center).
        6. Compute the scaled offset of D relative to the coarse-cell center.
        7. D' = fine-cell center + scaled offset.
        8. Convert D' back to Cartesian coordinates.

    Args:
        A, B, C: Reference triplet vertices.
        D: Point to embed the watermark into.
        watermark_value: Integer in [0, 255] encoding the target fine cell.
        params: WatermarkParams object.

    Returns:
        (D_prime, message): Shifted point and status string.
        D_prime is None on failure.
    """
    phi_D, rho_D = compute_polar_coords(A, B, C, D, params)
    if phi_D is None:
        return None, "Polar coordinate computation failed (degenerate case)"

    i_small_D, j_small_D, i_big, j_big = get_cell_indices_from_polar(phi_D, rho_D, params)

    phi_big_center, rho_big_center = get_cell_big_center(i_big, j_big, params)

    i_small_target = watermark_value % params.n_phi
    j_small_target = watermark_value // params.n_phi
    i_small_target = min(i_small_target, params.n_phi - 1)
    j_small_target = min(j_small_target, params.n_rho - 1)

    if DEBUG:
        logging.debug(f"\n  [Watermark info]")
        logging.debug(f"    watermark_value={watermark_value}")
        logging.debug(f"    D current fine cell: ({i_small_D}, {j_small_D})")
        logging.debug(f"    target fine cell:    ({i_small_target}, {j_small_target})")
        logging.debug(f"    coarse cell:         ({i_big}, {j_big})")

    phi_small_center, rho_small_center = get_cell_small_center_fixed(
        i_small_target, j_small_target, i_big, j_big, params
    )

    phi_offset_scaled, rho_offset_scaled = scale_offset_linear(
        phi_D, rho_D, phi_big_center, rho_big_center, params
    )

    if DEBUG:
        logging.debug(f"\n  [Offset / scaling]")
        logging.debug(f"    phi offset (before scale): {math.degrees(phi_D - phi_big_center):.6f} deg")
        logging.debug(f"    phi offset (scaled):       {math.degrees(phi_offset_scaled):.6f} deg")
        logging.debug(f"    rho offset (before scale): {rho_D - rho_big_center:.10e}")
        logging.debug(f"    rho offset (scaled):       {rho_offset_scaled:.10e}")

    phi_D_prime = phi_small_center + phi_offset_scaled
    rho_D_prime = rho_small_center + rho_offset_scaled

    if rho_D_prime < params.rho_min or rho_D_prime > params.rho_max:
        return None, f"Embedded rho out of range: {rho_D_prime}"

    BA_vec = np.array(A) - np.array(B)
    BC_vec = np.array(C) - np.array(B)
    L_ref = np.linalg.norm(BC_vec)

    D_prime = polar_to_cartesian(B, BA_vec, L_ref, phi_D_prime, rho_D_prime)

    if DEBUG:
        delta_x = D_prime[0] - D[0]
        delta_y = D_prime[1] - D[1]
        distance = math.sqrt(delta_x**2 + delta_y**2)
        logging.debug(f"\n  [Embedded Cartesian coords]")
        logging.debug(f"    D': ({D_prime[0]:.10e}, {D_prime[1]:.10e})")
        logging.debug(f"    displacement: dx={delta_x:.10e}, dy={delta_y:.10e}, dist={distance:.10e}")

    # Verify that D' lands in the same coarse cell as D
    phi_check, rho_check = compute_polar_coords(A, B, C, D_prime, params)
    if phi_check is not None:
        i_big_prime, j_big_prime = get_cell_big_index(phi_check, rho_check, params)
        if i_big_prime != i_big or j_big_prime != j_big:
            if DEBUG:
                logging.error(f"Coarse cell mismatch: ({i_big}, {j_big}) -> ({i_big_prime}, {j_big_prime})")
            logging.error("ERROR!!! Embedded point's big cell index inconsistent!")
            raise RuntimeError(
                f"Embedding failed: coarse cell inconsistent! "
                f"({i_big}, {j_big}) -> ({i_big_prime}, {j_big_prime})"
            )

    return D_prime, "Embedding successful"


def embed_point_with_watermark(A: Tuple[float, float],
                                B: Tuple[float, float],
                                C: Tuple[float, float],
                                D: Tuple[float, float],
                                i_big: int,
                                j_big: int,
                                params) -> Tuple[Optional[Tuple[float, float]], Optional[int], Optional[int]]:
    """
    Look up the watermark for coarse cell (i_big, j_big) and embed it at D.

    Returns:
        (D_prime, watermark_value, group_idx) on success; (None, None, None) on failure.
    """
    group_idx = hash_to_group_index(i_big, j_big)
    watermark_value = get_watermark_value(group_idx)
    D_prime, msg = embed_watermark(A, B, C, D, watermark_value, params)
    if D_prime is None:
        return None, None, None
    return D_prime, watermark_value, group_idx


# ==========================================
# Batch embedding
# ==========================================

def embed_geometry_watermark(coords: list, params) -> Tuple[list, list, dict, list]:
    """
    Embed watermarks into all eligible vertices of a single geometry part.

    The first 3 vertices are kept unchanged (needed as reference triplet).
    Embedding begins at vertex index 3.

    Args:
        coords: List of (x, y) tuples.
        params: WatermarkParams object.

    Returns:
        (embedded_coords, watermark_bits, stats, watermark_metadata)

        embedded_coords   : Modified coordinate list.
        watermark_bits    : Watermark values for successfully embedded vertices.
        stats             : Dict with keys 'total', 'embedded', 'skipped'.
        watermark_metadata: List of dicts per embedded vertex with keys:
            'point_idx', 'original_coord', 'embedded_coord',
            'watermark_value', 'group_idx', 'i_big', 'j_big'.
    """
    if len(coords) < 4:
        return coords, [], {"total": len(coords), "embedded": 0, "skipped": len(coords)}, []

    embedded_coords = coords[:3]
    watermark_bits = []
    watermark_metadata = []
    embed_count = 0
    skip_count = 0

    for i in range(3, len(coords)):
        if DEBUG:
            logging.debug(f"\n{'='*70}")
            logging.debug(f"[DEBUG] Vertex {i} — embedding")
            logging.debug(f"{'='*70}")

        A = embedded_coords[i - 3]
        B = embedded_coords[i - 2]
        C = embedded_coords[i - 1]
        D = coords[i]

        phi_D, rho_D = compute_polar_coords(A, B, C, D, params)
        if phi_D is None:
            embedded_coords.append(D)
            skip_count += 1
            continue

        if not should_embed_point(A, B, C, phi_D, rho_D, params):
            embedded_coords.append(D)
            skip_count += 1
            continue

        i_big, j_big = get_cell_big_index(phi_D, rho_D, params)
        D_prime, watermark_value, group_idx = embed_point_with_watermark(A, B, C, D, i_big, j_big, params)

        if D_prime is None:
            embedded_coords.append(D)
            skip_count += 1
        else:
            embedded_coords.append(D_prime)
            watermark_bits.append(watermark_value)
            watermark_metadata.append({
                'point_idx': i,
                'original_coord': D,
                'embedded_coord': D_prime,
                'watermark_value': watermark_value,
                'group_idx': group_idx,
                'i_big': i_big,
                'j_big': j_big
            })
            embed_count += 1
            if DEBUG:
                logging.debug(f"[DEBUG] Vertex {i}: embedded value {watermark_value} (group {group_idx})")
                logging.debug(f"  A:({A[0]:.10e},{A[1]:.10e}) B:({B[0]:.10e},{B[1]:.10e}) C:({C[0]:.10e},{C[1]:.10e})")
                logging.debug(f"  original: ({D[0]:.10e}, {D[1]:.10e})")
                logging.debug(f"  embedded: ({D_prime[0]:.10e}, {D_prime[1]:.10e})")

    stats = {
        "total": len(coords),
        "embedded": embed_count,
        "skipped": skip_count + 3  # include the 3 reference vertices
    }
    return embedded_coords, watermark_bits, stats, watermark_metadata
