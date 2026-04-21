# main.py
# Watermark system entry point
#
# Modes , set `sign` below or pass via CLI:
#   embed   - embed watermarks into all shapefiles, save to disk
#   extract - extract watermarks from watermarked shapefiles on disk
# eval - evaluate embedding quality , no-attack, reads from disk
# all - full batch evaluation with attacks , uses batch_run pipeline

import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from config import (
    DATA_DIR, DATA_WATERMARKED_DIR, DATA_RECOVERED_DIR,
    WATERMARK_EMBEDDED_DIR, WATERMARK_EXTRACTED_DIR, PARAMS,
    setup_logging
)
from embed_and_extract.embed import embed_all_shapefiles
from embed_and_extract.extract import extract_all_shapefiles
from embed_and_extract.eval import run_full_evaluation

# ── Mode ─────────────────────────────────────────────────────────────────────
# 'embed'   - embed only
# 'extract' - extract only
# 'eval' - evaluate , no attack
# 'all' - full batch evaluation with attacks , recommended
sign = "all"

# For 'all' mode: override data directory , set to None to use config.DATA_DIR
# Example: BATCH_DATA_DIR = r"data\data_middle"
BATCH_DATA_DIR = None


# ── Runners ───────────────────────────────────────────────────────────────────

def run_embed():
    print("\n" + "=" * 60)
    print("Embedding watermarks...")
    setup_logging("embed")
    embed_all_shapefiles(
        data_dir=DATA_DIR,
        output_shp_dir=DATA_WATERMARKED_DIR,
        output_watermark_dir=WATERMARK_EMBEDDED_DIR,
        params=PARAMS,
    )
    print("Done: embed")


def run_extract():
    print("\n" + "=" * 60)
    print("Extracting watermarks...")
    setup_logging("extract")
    extract_all_shapefiles(
        data_dir=DATA_WATERMARKED_DIR,
        output_shp_dir=DATA_RECOVERED_DIR,
        output_watermark_dir=WATERMARK_EXTRACTED_DIR,
        params=PARAMS,
    )
    print("Done: extract")


def run_eval():
    print("\n" + "=" * 60)
    print("Evaluating (no attack)...")
    setup_logging("eval")
    run_full_evaluation()
    print("Done: eval")


def run_batch():
    """Full batch evaluation with attacks via batch_run pipeline."""
    print("\n" + "=" * 60)
    print("Batch evaluation with attacks...")
    import batch_run

    # Inject --data-dir if BATCH_DATA_DIR is set
    if BATCH_DATA_DIR:
        saved_argv = sys.argv[:]
        sys.argv = [sys.argv[0], "--data-dir", BATCH_DATA_DIR]
        try:
            batch_run.main()
        finally:
            sys.argv = saved_argv
    else:
        batch_run.main()
    print("Done: batch")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print(f"CFPG-RW Watermark System  |  mode: {sign}")
    print("=" * 60)

    modes = {
        "embed":   run_embed,
        "extract": run_extract,
        "eval":    run_eval,
        "all":     run_batch,
    }

    if sign not in modes:
        print(f"[Error] Invalid mode '{sign}'. Valid modes: {list(modes)}")
        return

    modes[sign]()
    print(f"\n[Done] mode={sign}")


if __name__ == "__main__":
    main()
