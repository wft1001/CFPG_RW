# config.py
# Parameter and path configuration

import math
from dataclasses import dataclass
import logging
import os
import sys
import datetime


# Debug mode , set to 1 to enable verbose logging
DEBUG = 0
# ==========================================
# Path configuration
# ==========================================


# Project root directory (this repository)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Keep BASE_DIR for backward compatibility
BASE_DIR = PROJECT_ROOT
# Working directory for this project
work_path = PROJECT_ROOT

# SHP file root directory
test_log = 0
if test_log:
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "data_test")

    DATA_WATERMARKED_DIR = os.path.join(PROJECT_ROOT, "data", "data_watermarked")
    DATA_RECOVERED_DIR = os.path.join(PROJECT_ROOT, "data", "data_recovered")

    WATERMARK_EMBEDDED_DIR = os.path.join(PROJECT_ROOT, "data", "watermarks_embedded")
    WATERMARK_EXTRACTED_DIR = os.path.join(PROJECT_ROOT, "data", "watermarks_extracted")

    WATERMARK_VOTED_DIR = os.path.join(PROJECT_ROOT, "data", "watermarks_voted")
else:
    # Root directory for original SHP files
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "data_middle")
    # Output path for embedded watermark files
    WATERMARK_EMBEDDED_DIR = os.path.join(PROJECT_ROOT, "output", "watermarks_embedded")
    # Output path for watermarked SHP files
    DATA_WATERMARKED_DIR = os.path.join(PROJECT_ROOT, "output", "data_watermarked")
    # Output path for extracted watermark files
    WATERMARK_EXTRACTED_DIR = os.path.join(PROJECT_ROOT, "output", "watermarks_extracted")
    # Output path for voted watermark files
    WATERMARK_VOTED_DIR = os.path.join(PROJECT_ROOT, "output", "watermarks_voted")
    # Output path for recovered SHP files
    DATA_RECOVERED_DIR = os.path.join(PROJECT_ROOT, "output", "data_recovered")

# Root directory for evaluation results
EVAL_DIR = os.path.join(PROJECT_ROOT, 'eval_results')

# Watermark resource paths
WATERMARK_PATH = os.path.join(PROJECT_ROOT, "res", "watermark.txt")


# ==========================================
# Watermark algorithm parameters
# ==========================================
@dataclass
class WatermarkParams:
    """
    Core parameter class for the CFPG-RW watermarking algorithm.

    Contains:
    - Cell_Big (coarse grid) parameters: quantization in the angular and radial directions
    - Cell_Small (fine grid) parameters: sub-divisions within each coarse cell
    - Degeneracy detection thresholds: used to skip vertices unsuitable for embedding
    """

    # ===== Cell_Big parameters - radial direction , non-uniform grid via arctan-log transform =====
    rho_min: float = 0.1           # minimum radial ratio , dimensionless
    rho_max: float = 10.0          # maximum radial ratio , dimensionless
    rho_center: float = 1.0        # grid center; highest cell density at this ratio
    rho_compress_a: float = 1.0    # compression parameter , smaller = denser near center
    num_rho_cells: int = 256       # number of coarse cells in the radial direction

    # ===== Cell_Big parameters - angular direction , uniform grid =====
    num_phi_cells: int = 256       # number of coarse cells in the angular direction
    delta_phi_big: float = math.pi / (num_phi_cells / 2)  # angular quantization interval , ~11.25 deg

    # ===== Fitted bimodal parameters , rho range 0.5–2.5 =====
    # These values were derived from a global fit of the empirical rho distribution
    fit_alpha: float = 5.0         # Lorentzian sharpness , alpha
    fit_w: float = 0.4             # bimodal weight factor , fitted from empirical rho distribution
    fit_b: float = 0.03824312      # raw fitted baseline height , b_raw

    # ===== Segmentation boundaries =====
    rho_p_start: float = 0.5       # start of bimodal region
    rho_p_end: float = 2.5         # end of bimodal region

    # ===== Cell_Small parameters =====
    n_phi: int = 16                # fine-grid subdivisions in the angular direction
    n_rho: int = 16                # fine-grid subdivisions in the radial direction

    # ===== Degeneracy detection thresholds =====
    # Theoretical minimum edge length is 1e-7
    min_edge_length: float = 1e-7       # minimum edge length threshold
    # Theoretical minimum polar radius equals rho_min=0.1; this value has no practical effect
    min_polar_radius: float = 1e-7      # minimum polar radius , dimensionless, rho = |BD|/|BC|
    # In practice, embed rate is mainly governed by min_triangle_area and max_edge_length
    min_triangle_area: float = 1e-14    # minimum triangle area for numerical stability
    max_edge_length: float = 1e-3       # maximum edge length to avoid numerical issues

    # ===== Safety margin =====
    safety_margin: float = 0.99    # shrinkage factor keeping embedded points away from cell boundaries , 0 < s < 1

    # ===== Watermark capacity parameters =====
    k = 8                          # bits embedded per eligible vertex


# Global parameter instance
PARAMS = WatermarkParams()

# ==========================================
# Logging configuration
# ==========================================
LOG_DIR = os.path.join(work_path, "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def setup_logging(task_name="debug"):
    """Configure logging: writes to a timestamped file under LOG_DIR and to stdout."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"watermark_{task_name}_{timestamp}.log"
    log_file = os.path.join(LOG_DIR, log_filename)

    # Clear any existing handlers to avoid duplicate output
    root_logger = logging.getLogger()
    root_logger.handlers = []

    logging.basicConfig(
        level=logging.DEBUG if DEBUG else logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    print(f"[Logging] Log file created: {log_file}")
