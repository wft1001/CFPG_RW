# CFPG-RW

Reference implementation for the CFPG-RW reversible watermarking method on vector geographic data.

- Code repository: https://github.com/wft1001/CFPG)_RW
- License: MIT (see [LICENSE](LICENSE))

## What this repository contains

- Watermark embedding, extraction, and evaluation pipeline for shapefiles.
- Batch evaluation entrypoint without algorithm comparison (proposed method only): `batch_run.py`.
- Example local test data under `data/`.
- Reproducibility notes are maintained in repository history and inline comments.

## Quick start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run one batch evaluation (proposed method only)

```bash
python batch_run.py --data-dir "data/data_middle"
```

Results are written to:

- `eval_results/results/proposed/results.json`
- `eval_results/results/proposed/recovered_bits.csv`

### 3) Optional: run a small subset

```bash
python batch_run.py --data-dir "data/data_middle/America/district/Washington"
```

## Manuscript repository link statement

If your manuscript requires an explicit software availability statement, you can use:

"Code availability: The implementation is publicly available at https://github.com/wft1001/CFPG_RW under the MIT License."

## Distribution note

This repository is intended to be browsed as a normal Git repository with version history and plain files. It is not distributed as a single archive-only package.
