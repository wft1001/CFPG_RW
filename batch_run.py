"""Batch evaluation runner for the watermarking algorithm."""
import argparse
from collections import Counter
import json
import math
import os
import time
import traceback

import geopandas as gpd
import numpy as np

from config import DATA_DIR, WATERMARK_PATH, EVAL_DIR, PARAMS
from utils.data_utils import find_shp_files
from utils.watermark_image import load_watermark_bits
from utils.attacks import ATTACKS, apply_attack
from utils.metrics import compute_wm_metrics
from utils.watermark_utils import _get_watermark_manager
from utils.embed_utils import embed_geometry_watermark
from utils.extract_utils import extract_geometry_watermark
from utils.shp_utils import get_coords_from_geom, reconstruct_geometry

ALGORITHM_NAME = 'proposed'


def _init_wm_manager(watermark_bits: np.ndarray):
    """Inject given watermark bits into global WatermarkManager singleton."""
    mgr = _get_watermark_manager()
    wm_str = ''.join(str(int(b)) for b in watermark_bits)
    mgr.watermark_bits = wm_str
    mgr.watermark_length = len(wm_str)
    mgr.bits_per_group = PARAMS.k
    mgr.num_groups = math.ceil(len(wm_str) / PARAMS.k)


class ProposedAlgorithm:
    """Local proposed-only adapter that directly reuses watermark_test utils."""

    def get_name(self) -> str:
        return ALGORITHM_NAME

    def embed(self, gdf: gpd.GeoDataFrame, watermark_bits):
        watermark_bits = np.asarray(watermark_bits, dtype=np.uint8)
        _init_wm_manager(watermark_bits)

        new_geoms = []
        total_vertices = 0
        embedded_vertices = 0

        for _, row in gdf.iterrows():
            geom = row.geometry
            parts = get_coords_from_geom(geom)
            if not parts:
                new_geoms.append(geom)
                continue

            embedded_parts = []
            for part_coords in parts:
                total_vertices += len(part_coords)
                try:
                    emb_coords, _, stats, _ = embed_geometry_watermark(part_coords, PARAMS)
                    embedded_parts.append(emb_coords)
                    embedded_vertices += stats.get('embedded', 0)
                except RuntimeError:
                    embedded_parts.append(part_coords)

            new_geoms.append(reconstruct_geometry(embedded_parts, geom.geom_type))

        wm_gdf = gdf.copy()
        wm_gdf.geometry = new_geoms

        metadata = {
            'watermark_bits': watermark_bits,
            'total_vertices': total_vertices,
            'embedded_vertices': embedded_vertices,
        }
        return wm_gdf, metadata

    def extract(self, gdf: gpd.GeoDataFrame, metadata: dict):
        watermark_bits = metadata.get('watermark_bits')
        if watermark_bits is not None:
            _init_wm_manager(watermark_bits)
            wm_len = len(watermark_bits)
        else:
            wm_len = 1024

        all_records = []
        recovered_geoms = []

        for _, row in gdf.iterrows():
            geom = row.geometry
            parts = get_coords_from_geom(geom)
            if not parts:
                recovered_geoms.append(geom)
                continue

            recovered_parts = []
            for part_coords in parts:
                try:
                    rec_coords, _, _, wm_meta = extract_geometry_watermark(part_coords, PARAMS)
                    all_records.extend(wm_meta)
                    recovered_parts.append(rec_coords)
                except Exception:
                    recovered_parts.append(part_coords)

            recovered_geoms.append(reconstruct_geometry(recovered_parts, geom.geom_type))

        recovered_gdf = gdf.copy()
        recovered_gdf.geometry = recovered_geoms
        recovered_bits = self._vote_to_bits(all_records, wm_len)
        return {
            'recovered_bits': recovered_bits,
            'recovered_gdf': recovered_gdf,
        }

    def _vote_to_bits(self, records, wm_len: int):
        k = PARAMS.k
        num_groups = math.ceil(wm_len / k)

        votes = {i: [] for i in range(num_groups)}
        for rec in records:
            gidx = rec.get('group_idx', 0)
            wval = rec.get('watermark_value', 0)
            if 0 <= gidx < num_groups:
                votes[gidx].append(wval)

        bits = []
        max_val = (1 << k) - 1
        for i in range(num_groups):
            if votes[i]:
                cnt = Counter(votes[i])
                winner = cnt.most_common(1)[0][0]
                winner = max(0, min(winner, max_val))
            else:
                winner = 0

            for j in range(k - 1, -1, -1):
                bits.append((winner >> j) & 1)

        bits = bits[:wm_len]
        while len(bits) < wm_len:
            bits.append(0)

        return np.array(bits, dtype=np.uint8)

    def get_embed_metrics(self, original_gdf: gpd.GeoDataFrame, watermarked_gdf: gpd.GeoDataFrame, metadata: dict):
        errors = []
        for (_, row_o), (_, row_w) in zip(original_gdf.iterrows(), watermarked_gdf.iterrows()):
            parts_o = get_coords_from_geom(row_o.geometry)
            parts_w = get_coords_from_geom(row_w.geometry)
            for po, pw in zip(parts_o, parts_w):
                for (xo, yo), (xw, yw) in zip(po, pw):
                    errors.append(math.sqrt((xw - xo) ** 2 + (yw - yo) ** 2))

        if errors:
            arr = np.array(errors)
            rmse = float(np.sqrt(np.mean(arr ** 2)))
            max_err = float(np.max(arr))
            mean_err = float(np.mean(arr))
            min_err = float(np.min(arr))
        else:
            rmse = max_err = mean_err = min_err = 0.0

        total_v = metadata.get('total_vertices', 0)
        emb_v = metadata.get('embedded_vertices', 0)
        k = PARAMS.k
        return {
            'total_vertices': total_v,
            'embedded_vertices': emb_v,
            'embedded_bits': emb_v * k,
            'capacity_bpv': (emb_v * k / total_v) if total_v > 0 else 0.0,
            'embed_rate': (emb_v / total_v) if total_v > 0 else 0.0,
            'rmse': rmse,
            'max_error': max_err,
            'mean_error': mean_err,
            'min_error': min_err,
            'recovery_rmse': None,
            'recovery_max_error': None,
            'recovery_mean_error': None,
        }


def _gdf_recovery_errors(gdf_orig, gdf_recovered):
    """
    Compute per-vertex recovery errors between original and recovered GeoDataFrames.
    Only counts vertices whose count matches between original and recovered part.
    Returns dict with rmse, max_error, mean_error, or None values if no comparable vertices.
    """
    errors = []
    for (_, ro), (_, rr) in zip(gdf_orig.iterrows(), gdf_recovered.iterrows()):
        parts_o = get_coords_from_geom(ro.geometry)
        parts_r = get_coords_from_geom(rr.geometry)
        for po, pr in zip(parts_o, parts_r):
            if len(po) != len(pr):
                continue  # vertex count changed , e.g. vertex_delete attack – skip
            for (xo, yo), (xr, yr) in zip(po, pr):
                errors.append(math.sqrt((xr - xo) ** 2 + (yr - yo) ** 2))
    if not errors:
        return {'recovery_rmse': None, 'recovery_max_error': None, 'recovery_mean_error': None}
    arr = np.array(errors)
    return {
        'recovery_rmse':       float(np.sqrt(np.mean(arr ** 2))),
        'recovery_max_error':  float(np.max(arr)),
        'recovery_mean_error': float(np.mean(arr)),
    }


def run_proposed_algorithm(algo, shp_path, watermark_bits, attack_list):
    """Dedicated runner for proposed algorithm using local embed/extract functions."""

    gdf = gpd.read_file(shp_path)
    wm_gdf, metadata = algo.embed(gdf, watermark_bits)

    embed_metrics = algo.get_embed_metrics(gdf, wm_gdf, metadata)

    result_na = algo.extract(wm_gdf, metadata)
    rec_na = result_na.get('recovered_bits', np.zeros(len(watermark_bits), dtype=np.uint8))
    wm_mets_na = compute_wm_metrics(watermark_bits, rec_na)
    rec_gdf_na = result_na.get('recovered_gdf')
    rec_errs_na = _gdf_recovery_errors(gdf, rec_gdf_na) if rec_gdf_na is not None else \
                  {'recovery_rmse': None, 'recovery_max_error': None, 'recovery_mean_error': None}

    no_attack = {
        **embed_metrics,
        **wm_mets_na,
        **rec_errs_na,
        'recovered_bits': rec_na.tolist(),
    }

    attacks_result = {}
    for attack_info in attack_list:
        attack_name = attack_info['name']
        try:
            att_gdf = apply_attack(wm_gdf, attack_info['type'], attack_info['params'])
            if len(att_gdf) == 0:
                attacks_result[attack_name] = {
                    'ber': 1.0, 'nc': 0.0, 'wm_accuracy_pct': 0.0,
                    'point_total_bits': len(watermark_bits),
                    'point_matched_bits': 0,
                    'recovery_rmse': None,
                    'error': 'empty after attack',
                }
                continue

            atk_result = algo.extract(att_gdf, metadata)
            rec_atk = atk_result.get('recovered_bits',
                                     np.zeros(len(watermark_bits), dtype=np.uint8))
            wm_mets_atk = compute_wm_metrics(watermark_bits, rec_atk)
            attacks_result[attack_name] = {
                **wm_mets_atk,
                'recovery_rmse': None,
                'recovered_bits': rec_atk.tolist(),
            }
        except Exception as e:
            attacks_result[attack_name] = {
                'ber': 1.0, 'nc': 0.0, 'wm_accuracy_pct': 0.0,
                'point_total_bits': len(watermark_bits),
                'point_matched_bits': 0,
                'recovery_rmse': None,
                'error': str(e),
            }

    return {
        'algorithm': algo.get_name(),
        'shp_file': shp_path,
        'no_attack': no_attack,
        'attacks': attacks_result,
    }

def build_algorithm():
    """Instantiate local proposed algorithm."""
    return ProposedAlgorithm()


# ── Storage ─────────────────────────────────────────────────────────────────


def _strip_unserializable(obj):
    """Recursively remove numpy arrays and other non-JSON-serializable values."""
    if isinstance(obj, dict):
        return {k: _strip_unserializable(v) for k, v in obj.items()
                if not isinstance(v, np.ndarray)}
    if isinstance(obj, list):
        return [_strip_unserializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def save_algo_results(results: list, output_dir: str):
    """
    Save per-algorithm results to {output_dir}/{algo_name}/results.json.

    recovered_bits (numpy arrays) are intentionally excluded: metrics derived
    from them (ber, nc, wm_accuracy_pct) are already serialized.
    """
    algo_dir = os.path.join(output_dir, ALGORITHM_NAME)
    os.makedirs(algo_dir, exist_ok=True)

    json_path = os.path.join(algo_dir, 'results.json')
    serializable = _strip_unserializable(results)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)

    print(f"  Saved {len(results)} records → {json_path}")


def save_bits_csv(results: list, output_dir: str):
    """
    Save recovered_bits per (dataset, attack) to CSV for visualization.
    Columns: dataset, attack, ber, nc, b0, b1, ..., b1023
    Output: {output_dir}/{algo_name}/recovered_bits.csv
    """
    import csv
    algo_dir = os.path.join(output_dir, ALGORITHM_NAME)
    os.makedirs(algo_dir, exist_ok=True)
    csv_path = os.path.join(algo_dir, 'recovered_bits.csv')

    n_bits = 1024
    bit_cols = [f'b{i}' for i in range(n_bits)]
    fieldnames = ['dataset', 'attack', 'ber', 'nc'] + bit_cols

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for record in results:
            if 'error' in record:
                continue
            dataset = record.get('dataset', '')

            # no_attack row
            na = record.get('no_attack', {})
            bits = na.get('recovered_bits', [0] * n_bits)
            row = {'dataset': dataset, 'attack': 'no_attack',
                   'ber': na.get('ber', ''), 'nc': na.get('nc', '')}
            row.update({f'b{i}': bits[i] for i in range(min(n_bits, len(bits)))})
            writer.writerow(row)

            # per-attack rows
            for atk_name, atk in record.get('attacks', {}).items():
                bits = atk.get('recovered_bits', [0] * n_bits)
                row = {'dataset': dataset, 'attack': atk_name,
                       'ber': atk.get('ber', ''), 'nc': atk.get('nc', '')}
                row.update({f'b{i}': bits[i] for i in range(min(n_bits, len(bits)))})
                writer.writerow(row)

    print(f"  Saved bits CSV ({len(results)} datasets) → {csv_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description='Batch watermark evaluation framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--algorithms', '-a',
        nargs='+',
        choices=[ALGORITHM_NAME],
        default=[ALGORITHM_NAME],
        metavar='ALGO',
        help=f"Algorithms to run (default: {ALGORITHM_NAME}). Choices: {[ALGORITHM_NAME]}",
    )
    parser.add_argument(
        '--output-dir', '-o',
        default=os.path.join(EVAL_DIR, 'results'),
        help='Directory for per-algorithm result files (default: EVAL_DIR/results/)',
    )
    parser.add_argument(
        '--data-dir', '-d',
        default=None,
        help='Override DATA_DIR: root folder to search for .shp files (default: config.DATA_DIR)',
    )
    return parser.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    watermark_bits = load_watermark_bits(WATERMARK_PATH)
    data_dir = args.data_dir if args.data_dir else DATA_DIR
    shp_files = find_shp_files(data_dir)

    print(f"Watermark: {len(watermark_bits)} bits, sum={watermark_bits.sum()}")
    print(f"Datasets:  {len(shp_files)} shp files in {data_dir}")
    print(f"Attacks:   {len(ATTACKS)}")
    print(f"Algorithms:{args.algorithms}")
    print(f"Output:    {args.output_dir}")

    global_t0 = time.time()

    algo_name = ALGORITHM_NAME
    print(f"\n{'='*60}")
    print(f"[{algo_name}] Starting ({len(shp_files)} datasets × {len(ATTACKS)} attacks)")
    print(f"{'='*60}")

    algo_instance = build_algorithm()
    algo_results = []
    algo_t0 = time.time()

    for idx, shp_path in enumerate(shp_files, 1):
        rel_path = os.path.relpath(shp_path, DATA_DIR)
        dataset_name = rel_path.replace(os.sep, '/')
        print(f"\n  [{idx}/{len(shp_files)}] {dataset_name}")

        try:
            t0 = time.time()
            result = run_proposed_algorithm(algo_instance, shp_path, watermark_bits, ATTACKS)
            elapsed = time.time() - t0

            result['dataset'] = dataset_name
            result['elapsed_seconds'] = round(elapsed, 3)
            algo_results.append(result)

            na = result.get('no_attack', {})
            print(f"    BER={na.get('ber', '?'):.4f}  "
                  f"acc={na.get('wm_accuracy_pct', '?'):.2f}%  "
                  f"NC={na.get('nc', '?'):.4f}  "
                  f"rmse={na.get('rmse', '?'):.2e}  "
                  f"t={elapsed:.1f}s")

            if elapsed > 600:
                print(f"    WARNING: task took {elapsed:.0f}s (>10 min)")

        except Exception as e:
            print(f"    ERROR: {e}")
            traceback.print_exc()
            algo_results.append({
                'algorithm': algo_name,
                'dataset': dataset_name,
                'shp_file': shp_path,
                'error': str(e),
            })

    algo_elapsed = time.time() - algo_t0
    success = sum(1 for r in algo_results if 'error' not in r)
    print(f"\n  [{algo_name}] Done: {success}/{len(shp_files)} ok, "
          f"elapsed={algo_elapsed:.1f}s")

    save_algo_results(algo_results, args.output_dir)
    save_bits_csv(algo_results, args.output_dir)

    total_elapsed = time.time() - global_t0
    print(f"\n{'='*60}")
    print(f"All done. Total elapsed: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"Results in: {args.output_dir}")
    print("Run summarize_results.py to generate CSV tables.")


if __name__ == '__main__':
    main()
