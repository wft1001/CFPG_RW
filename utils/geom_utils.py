# geom_utils.py
# Geometry utilities: coordinate frame construction, cell indexing, degeneracy checks

import math
import numpy as np
from typing import Tuple, Optional
from shapely.geometry import Polygon, LineString, MultiPolygon, MultiLineString
from config import DEBUG, PARAMS
import logging


# ==========================================
# Derived parameter computation , global normalized PDF
# ==========================================

def lorentzian(x, alpha, center):
    """Lorentzian distribution helper."""
    return (alpha / (math.pi * (1 + (alpha * (x - center))**2)))


def double_peak_pdf_raw(x, alpha, w):
    """Raw double-peak PDF helper."""
    return w * (lorentzian(x, alpha, 1.0) + lorentzian(x, alpha, 2.0))


def generate_rho_edges_by_pdf(params) -> np.ndarray:
    """
    Generate non-uniform rho grid boundaries via numerical integration of a normalized PDF.

    Steps:
        1. Sample the continuous PDF on a fine x-axis (100,000 points).
        2. Normalize so total area = 1.
        3. Compute CDF numerically.
        4. Invert CDF to find grid boundaries.

    Returns:
        Array of length (num_rho_cells + 1) with rho boundary values.
    """
    sample_x = np.linspace(params.rho_min, params.rho_max, 100000)
    dx = sample_x[1] - sample_x[0]

    b_raw = params.fit_b
    pdf_raw = np.full_like(sample_x, b_raw, dtype=np.float64)

    mask = (sample_x >= params.rho_p_start) & (sample_x < params.rho_p_end)
    h_at_start = double_peak_pdf_raw(params.rho_p_start, params.fit_alpha, params.fit_w)
    pdf_raw[mask] += (double_peak_pdf_raw(sample_x[mask], params.fit_alpha, params.fit_w) - h_at_start)

    total_area = (np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)(pdf_raw, sample_x)
    pdf_normalized = pdf_raw / total_area

    cdf = np.cumsum(pdf_normalized) * dx
    cdf /= cdf[-1]

    targets = np.linspace(0, 1, params.num_rho_cells + 1)
    edges = [params.rho_min]
    for t in targets[1:-1]:
        idx = np.searchsorted(cdf, t)
        edges.append(sample_x[idx])
    edges.append(params.rho_max)

    return np.array(edges)


def compute_derived_params(params) -> None:
    """
    Compute and attach derived parameters to the PARAMS object.

    Derived attributes added to params:
        N              : total fine-cell count = n_phi * n_rho
        k              : bits embeddable per vertex = log2(N)
        delta_phi_big  : angular coarse-cell width (radians)
        delta_phi_small: angular fine-cell width (radians)
        rho_edges      : rho boundary array (length num_rho_cells + 1)
        rho_centers    : rho center array (length num_rho_cells)
        rho_widths     : rho width array (length num_rho_cells)
    """
    params.N = params.n_phi * params.n_rho
    params.k = int(math.log2(params.N))

    params.delta_phi_big = 2 * math.pi / params.num_phi_cells
    params.delta_phi_small = params.delta_phi_big / params.n_phi

    params.rho_edges = generate_rho_edges_by_pdf(params)
    params.rho_centers = (params.rho_edges[:-1] + params.rho_edges[1:]) / 2.0
    params.rho_widths = np.diff(params.rho_edges)

    if DEBUG:
        logging.debug("[Derived parameters computed]")
        logging.debug(f"  N (fine cells): {params.N}")
        logging.debug(f"  k (bits/vertex): {params.k}")
        logging.debug(f"  num_phi_cells: {params.num_phi_cells}")
        logging.debug(f"  delta_phi_big: {math.degrees(params.delta_phi_big):.4f} deg")
        logging.debug(f"  delta_phi_small: {math.degrees(params.delta_phi_small):.4f} deg")
        logging.debug(f"  num_rho_cells: {params.num_rho_cells}")
        logging.debug(f"  rho range: [{params.rho_min:.6f}, {params.rho_max:.6f}]")
        logging.debug(f"  rho_widths min/max: {params.rho_widths.min():.10f} / {params.rho_widths.max():.10f}")


# Compute derived params at module import time
compute_derived_params(PARAMS)


# ==========================================
# Basic geometry calculations
# ==========================================

def get_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Return the Euclidean distance between two points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def calculate_triangle_area(A: Tuple[float, float],
                            B: Tuple[float, float],
                            C: Tuple[float, float]) -> float:
    """Return the area of triangle ABC using the cross-product formula."""
    vec_AB = np.array(B) - np.array(A)
    vec_AC = np.array(C) - np.array(A)
    cross = vec_AB[0] * vec_AC[1] - vec_AB[1] * vec_AC[0]
    return abs(cross) / 2.0


# ==========================================
# Angle normalization
# ==========================================

def normalize_angle(angle: float) -> float:
    """Normalize an angle to the half-open interval (-π, π].

    Values numerically close to ±π are snapped to π to handle floating-point jitter.
    """
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle <= -math.pi:
        angle += 2 * math.pi

    EPSILON = 1e-8
    if abs(angle - math.pi) < EPSILON or abs(angle + math.pi) < EPSILON:
        angle = math.pi
    return angle


# ==========================================
# Polar coordinate frame , triplet-defined
# ==========================================

def compute_polar_coords(A: Tuple[float, float],
                         B: Tuple[float, float],
                         C: Tuple[float, float],
                         D: Tuple[float, float],
                         params) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute the polar coordinates (phi, rho) of point D in the local frame defined by A, B, C.

    The frame origin is B; the reference direction is BA; the scale is |BC|.

    Returns:
        (phi, rho) on success, (None, None) for degenerate cases.
    """
    BA_vec = np.array(A) - np.array(B)
    BC_vec = np.array(C) - np.array(B)
    BD_vec = np.array(D) - np.array(B)

    len_BA = np.linalg.norm(BA_vec)
    len_BC = np.linalg.norm(BC_vec)
    len_BD = np.linalg.norm(BD_vec)

    if len_BA < params.min_edge_length or len_BC < params.min_edge_length:
        return None, None
    if len_BD < params.min_polar_radius * len_BC:
        return None, None
    if len_BC > params.max_edge_length:
        return None, None

    phi_BA = math.atan2(BA_vec[1], BA_vec[0])
    phi_BD = math.atan2(BD_vec[1], BD_vec[0])
    phi = phi_BD - phi_BA

    while phi >= math.pi:
        phi -= 2 * math.pi
    while phi < -math.pi:
        phi += 2 * math.pi

    rho = len_BD / len_BC

    if DEBUG:
        logging.debug("  ===== Polar coordinate conversion =====")
        logging.debug(f"  A: ({A[0]:.16f}, {A[1]:.16f})")
        logging.debug(f"  B: ({B[0]:.16f}, {B[1]:.16f})")
        logging.debug(f"  C: ({C[0]:.16f}, {C[1]:.16f})")
        logging.debug(f"  D: ({D[0]:.16f}, {D[1]:.16f})")
        logging.debug(f"  |BA|={len_BA:.16f}, |BC|={len_BC:.16f}, |BD|={len_BD:.16f}")
        logging.debug(f"  phi(BA)={math.degrees(phi_BA):.6f} deg, phi(BD)={math.degrees(phi_BD):.6f} deg")
        logging.debug(f"  phi={math.degrees(phi):.6f} deg, rho={rho:.16f}")

    return phi, rho


def polar_to_cartesian(B: Tuple[float, float],
                       BA_vec: np.ndarray,
                       L_ref: float,
                       phi: float,
                       rho: float) -> Tuple[float, float]:
    """Convert local polar coordinates (phi, rho) back to Cartesian coordinates."""
    phi_BA = math.atan2(BA_vec[1], BA_vec[0])
    phi_D = phi_BA + phi
    dist_BD = rho * L_ref
    D_x = B[0] + dist_BD * math.cos(phi_D)
    D_y = B[1] + dist_BD * math.sin(phi_D)
    return (D_x, D_y)


# ==========================================
# Cell index computation
# ==========================================

def get_cell_big_index(phi: float, rho: float, params) -> Tuple[int, int]:
    """
    Return the coarse-cell index (i_big, j_big) for polar coordinates (phi, rho).

    Angular direction (i_big) uses uniform quantization.
    Radial direction (j_big) uses non-uniform quantization via precomputed rho_edges.

    Args:
        phi: Angle in radians, range [-π, π].
        rho: Distance ratio (dimensionless).
        params: WatermarkParams with derived parameters.

    Returns:
        (i_big, j_big) coarse-cell indices.
    """
    phi = normalize_angle(phi)
    phi_shifted = phi + math.pi
    i_big = int(phi_shifted / params.delta_phi_big) % params.num_phi_cells

    j_big = np.searchsorted(params.rho_edges, rho, side='right') - 1
    j_big = max(0, min(j_big, params.num_rho_cells - 1))

    if DEBUG:
        logging.debug("  ===== Coarse cell index =====")
        logging.debug(f"  phi={math.degrees(phi):.6f} deg, rho={rho:.10f}")
        logging.debug(f"  i_big={i_big}, j_big={j_big}")
        logging.debug(f"  rho range: [{params.rho_edges[j_big]:.10f}, {params.rho_edges[j_big+1]:.10f}]")

    return i_big, j_big


def get_cell_big_center(i_big: int, j_big: int, params) -> Tuple[float, float]:
    """
    Return the center polar coordinates (phi_center, rho_center) of coarse cell (i_big, j_big).

    Angular center uses uniform spacing; radial center uses the precomputed rho_centers array.
    """
    phi_center = (i_big + 0.5) * params.delta_phi_big - math.pi
    rho_center = params.rho_centers[j_big]

    if DEBUG:
        logging.debug("  ===== Coarse cell center =====")
        logging.debug(f"  (i_big={i_big}, j_big={j_big})")
        logging.debug(f"  phi_center={math.degrees(phi_center):.6f} deg, rho_center={rho_center:.10f}")

    return phi_center, rho_center


def get_cell_small_index(phi: float, rho: float,
                         phi_big_center: float, rho_big_center: float,
                         params) -> Tuple[int, int]:
    """Return the fine-cell index (i_small, j_small) within the coarse cell."""
    i_big, j_big = get_cell_big_index(phi, rho, params)

    phi_rel = phi - (phi_big_center - params.delta_phi_big / 2)
    i_small = int(phi_rel / params.delta_phi_small)

    rho_big_min = params.rho_edges[j_big]
    delta_rho_big_local = params.rho_edges[j_big + 1] - rho_big_min
    delta_rho_small_local = delta_rho_big_local / params.n_rho
    rho_rel = rho - rho_big_min
    j_small = int(rho_rel / delta_rho_small_local)

    if DEBUG:
        logging.debug("  ===== Fine cell index =====")
        logging.debug(f"  phi={math.degrees(phi):.6f} deg, rho={rho:.16f}")
        logging.debug(f"  i_small={i_small}, j_small={j_small}")

    return i_small, j_small


def get_cell_small_center(i_small: int, j_small: int,
                          i_big: int, j_big: int,
                          params) -> Tuple[float, float]:
    """
    Return the center polar coordinates (phi, rho) of fine cell (i_small, j_small)
    within coarse cell (i_big, j_big).

    Uses the actual non-uniform rho_edges for accurate radial boundary computation.
    """
    phi_big_min = (i_big + 0.0) * params.delta_phi_big - math.pi
    phi_small_min = phi_big_min + i_small * params.delta_phi_small
    phi_small_center = phi_small_min + 0.5 * params.delta_phi_small

    rho_big_min = params.rho_edges[j_big]
    rho_big_max = params.rho_edges[j_big + 1]
    delta_rho_big_local = rho_big_max - rho_big_min

    rho_small_min = rho_big_min + j_small * (delta_rho_big_local / params.n_rho)
    rho_small_center = rho_small_min + 0.5 * (delta_rho_big_local / params.n_rho)

    if DEBUG:
        logging.debug("  ===== Fine cell center =====")
        logging.debug(f"  (i_small={i_small}, j_small={j_small}), (i_big={i_big}, j_big={j_big})")
        logging.debug(f"  phi={math.degrees(phi_small_center):.6f} deg, rho={rho_small_center:.10f}")

    return phi_small_center, rho_small_center


# ==========================================
# Embedding eligibility check
# ==========================================

def should_embed_point(A: Tuple[float, float],
                       B: Tuple[float, float],
                       C: Tuple[float, float],
                       phi_big_center: float,
                       rho_big_center: float,
                       params) -> bool:
    """
    Return True if the current triplet (A, B, C) satisfies all embedding preconditions.

    Checks:
        1. Edge lengths are above the minimum threshold.
        2. Triangle area is above the minimum threshold.
        3. The coarse-cell center rho lies within the valid range.
    """
    len_AB = get_distance(A, B)
    len_BC = get_distance(B, C)

    if len_AB < params.min_edge_length or len_BC < params.min_edge_length:
        return False

    if calculate_triangle_area(A, B, C) < params.min_triangle_area:
        return False

    if rho_big_center < params.rho_min or rho_big_center > params.rho_max:
        return False

    return True


# ==========================================
# Offset scaling / restoring , linear rho space
# ==========================================

def scale_offset_linear(phi_D: float, rho_D: float,
                         phi_big_center: float, rho_big_center: float,
                         params) -> Tuple[float, float]:
    """
    Compute the scaled displacement from the coarse-cell center to point D.

    Angular: phi_offset_scaled = (phi_D - phi_big_center) / n_phi * safety_margin
    Radial:  rho_offset_scaled = (rho_D - rho_big_center) / n_rho * safety_margin

    Returns:
        (phi_offset_scaled, rho_offset_scaled)
    """
    phi_offset = normalize_angle(phi_D - phi_big_center)
    phi_offset_scaled = (phi_offset / params.n_phi) * params.safety_margin

    rho_offset = rho_D - rho_big_center
    rho_offset_scaled = (rho_offset / params.n_rho) * params.safety_margin

    return phi_offset_scaled, rho_offset_scaled


def restore_offset_linear(phi_D_prime: float, rho_D_prime: float,
                           phi_small_center: float, rho_small_center: float,
                           params) -> Tuple[float, float]:
    """
    Recover the original offset from D' (embedded point) relative to the fine-cell center.

    This is the exact inverse of scale_offset_linear.

    Angular: phi_offset = (phi_D' - phi_small_center) * n_phi / safety_margin
    Radial:  rho_offset = (rho_D' - rho_small_center) * n_rho / safety_margin

    Returns:
        (phi_offset, rho_offset) — offsets relative to the coarse-cell center.
    """
    phi_rel = normalize_angle(phi_D_prime - phi_small_center)
    phi_offset = (phi_rel * params.n_phi) / params.safety_margin

    rho_rel = rho_D_prime - rho_small_center
    rho_offset = (rho_rel * params.n_rho) / params.safety_margin

    return phi_offset, rho_offset


# ==========================================
# Unified cell index interface
# ==========================================

def get_cell_indices_from_polar(phi: float, rho: float, params) -> Tuple[int, int, int, int]:
    """
    Compute all four cell indices from polar coordinates (phi, rho).

    Returns:
        (i_small, j_small, i_big, j_big)

    Guarantees that identical (phi, rho) inputs always produce the same tuple,
    both during embedding and extraction.
    """
    phi = normalize_angle(phi)

    phi_shifted = phi + math.pi
    i_big = int(phi_shifted / params.delta_phi_big) % params.num_phi_cells

    j_big = np.searchsorted(params.rho_edges, rho, side='right') - 1
    j_big = max(0, min(j_big, params.num_rho_cells - 1))

    phi_big_min = i_big * params.delta_phi_big - math.pi
    phi_rel = phi - phi_big_min
    if phi_rel < 0:
        phi_rel += 2 * math.pi
    elif phi_rel >= params.delta_phi_big:
        phi_rel -= 2 * math.pi

    i_small = int(phi_rel / params.delta_phi_small)
    i_small = max(0, min(i_small, params.n_phi - 1))

    rho_big_min = params.rho_edges[j_big]
    rho_big_max = params.rho_edges[j_big + 1]
    delta_rho_big_local = rho_big_max - rho_big_min
    rho_rel = rho - rho_big_min
    delta_rho_small_local = delta_rho_big_local / params.n_rho

    j_small = int(rho_rel / delta_rho_small_local)
    j_small = max(0, min(j_small, params.n_rho - 1))

    if DEBUG:
        logging.debug("  ===== get_cell_indices_from_polar =====")
        logging.debug(f"  phi={math.degrees(phi):.4f} deg, rho={rho:.6f}")
        logging.debug(f"  -> i_small={i_small}, j_small={j_small}, i_big={i_big}, j_big={j_big}")

    return i_small, j_small, i_big, j_big


def get_cell_small_center_fixed(i_small: int, j_small: int,
                                 i_big: int, j_big: int, params) -> Tuple[float, float]:
    """
    Compute the fine-cell center using the actual non-uniform rho_edges data.

    This is the preferred version and should be used instead of get_cell_small_center
    in production code.

    Args:
        i_small, j_small: Fine-cell indices.
        i_big, j_big: Owning coarse-cell indices.
        params: Parameter object.

    Returns:
        (phi_small_center, rho_small_center)
    """
    phi_big_min = i_big * params.delta_phi_big - math.pi
    phi_small_min = phi_big_min + i_small * params.delta_phi_small
    phi_small_center = phi_small_min + 0.5 * params.delta_phi_small

    rho_big_min = params.rho_edges[j_big]
    rho_big_max = params.rho_edges[j_big + 1]
    delta_rho_big_local = rho_big_max - rho_big_min

    rho_small_min = rho_big_min + j_small * (delta_rho_big_local / params.n_rho)
    rho_small_center = rho_small_min + 0.5 * (delta_rho_big_local / params.n_rho)

    if DEBUG:
        logging.debug("  ===== get_cell_small_center_fixed =====")
        logging.debug(f"  (i_small={i_small}, j_small={j_small}), (i_big={i_big}, j_big={j_big})")
        logging.debug(f"  phi={math.degrees(phi_small_center):.4f} deg, rho={rho_small_center:.6f}")

    return phi_small_center, rho_small_center
