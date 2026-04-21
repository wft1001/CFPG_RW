# eval.py
# Evaluation entry point: watermark consistency check + map coordinate comparison

import os
import sys
from tqdm import tqdm
import geopandas as gpd
from typing import List, Dict

from config import (
    DATA_DIR,
    DATA_WATERMARKED_DIR, WATERMARK_EMBEDDED_DIR, setup_logging,
    DATA_RECOVERED_DIR, WATERMARK_EXTRACTED_DIR, WATERMARK_VOTED_DIR, PARAMS
)
from utils.data_utils import find_shp_files, read_shapefile
from utils.eval_utils import (
    compare_watermark_files,
    compare_geometry_coords,
    aggregate_watermark_stats,
    aggregate_geometry_stats,
    format_watermark_stats,
    format_geometry_stats
)
from utils.shp_utils import get_coords_from_geom
from config import DEBUG


# ==========================================
# Path resolution helpers
# ==========================================

def get_watermark_file_path(shp_path: str,
                             base_dir: str,
                             source_root: str,
                             geom_id: int,
                             suffix: str,
                             osm_id: str = None) -> str:
    """Resolve the watermark text file path for a given geometry."""
    from utils.data_utils import get_watermark_txt_path
    return get_watermark_txt_path(shp_path, base_dir, source_root, geom_id, suffix, osm_id)


def get_corresponding_shp_path(source_shp: str,
                                target_dir: str,
                                source_root: str) -> str:
    """
    Return the counterpart shapefile path under target_dir, preserving relative structure.

    Example:
        source_shp  = /data/Asia/building.shp
        target_dir  = /output/data_watermarked
        source_root = /data
        returns     = /output/data_watermarked/Asia/building.shp
    """
    from utils.data_utils import get_processed_shp_path
    return get_processed_shp_path(source_shp, target_dir, source_root)


# ==========================================
# Watermark consistency evaluation
# ==========================================

def evaluate_watermark_consistency(shp_files: List[str],
                                   source_root: str,
                                   embedded_dir: str,
                                   extracted_dir: str) -> Dict:
    """
    Evaluate watermark embedding/extraction consistency across all shapefiles.

    Performs:
        1. Per-vertex comparison between embedded and extracted watermark values.
        2. Majority-vote per hash group to recover the watermark sequence.
        3. Comparison of the voted sequence against the original watermark.

    Args:
        shp_files: List of source shapefile paths.
        source_root: Source root directory.
        embedded_dir: Directory containing per-geometry embedded watermark files.
        extracted_dir: Directory containing per-geometry extracted watermark files.

    Returns:
        Summary statistics dict.
    """
    from utils.eval_utils import vote_watermark_by_group, print_voting_results

    print("\n" + "=" * 70)
    print("[Task 1] Watermark consistency (per-vertex comparison + voting)")
    print("=" * 70)
    print(f"Embedded watermark dir: {embedded_dir}")
    print(f"Extracted watermark dir: {extracted_dir}")

    all_stats = []
    failed_geometries = []
    all_embedded_records = []
    all_extracted_records = []

    for shp_path in tqdm(shp_files, desc="Comparing watermarks"):
        try:
            gdf = read_shapefile(shp_path)

            for geom_idx, row in gdf.iterrows():
                osm_id = row.get('osm_id', None)

                embedded_path = get_watermark_file_path(
                    shp_path, embedded_dir, source_root, geom_idx, "watermark_embedded",
                    osm_id=osm_id
                )
                extracted_path = get_watermark_file_path(
                    shp_path, extracted_dir, source_root, geom_idx, "watermark_extracted",
                    osm_id=osm_id
                )

                geom_coords = get_coords_from_geom(row.geometry)
                geom_total_vertices = sum(len(part) for part in geom_coords)

                stats = compare_watermark_files(
                    embedded_path, extracted_path, shp_path,
                    params=PARAMS, geom_id=geom_idx, osm_id=osm_id
                )

                if stats is not None:
                    stats['geom_total_vertices'] = geom_total_vertices
                    all_stats.append(stats)

                    if 'embedded_records' in stats:
                        all_embedded_records.extend(stats['embedded_records'])
                    if 'extracted_records' in stats:
                        all_extracted_records.extend(stats['extracted_records'])

                    if stats["mismatched_points"] > 0:
                        geom_coords2 = get_coords_from_geom(gdf.geometry.iloc[geom_idx])
                        failed_geometries.append({
                            "shp_file": os.path.basename(shp_path),
                            "geom_id": geom_idx,
                            "mismatched_points": stats["mismatched_points"],
                            "accuracy": stats["accuracy"],
                            "mismatches": stats["mismatches"],
                            "geom_coords": geom_coords2,
                            "embedding_stats": stats.get("embedding_stats", {}),
                            "recovery_stats": stats.get("recovery_stats", {})
                        })

        except Exception as e:
            print(f"\n[Error] {os.path.basename(shp_path)}: {e}")
            continue

    summary = aggregate_watermark_stats(all_stats)
    print(format_watermark_stats(summary, "[Watermark Consistency — per-vertex]"))

    if all_extracted_records:
        voting_results = vote_watermark_by_group(all_extracted_records)
        print_voting_results(voting_results, "Majority vote on extracted watermark groups")
        summary['voting_results'] = voting_results

        voted_watermark = voting_results.get('corrected_sequence', [])
        if voted_watermark:
            from utils.data_utils import ensure_dir_exists
            ensure_dir_exists(WATERMARK_VOTED_DIR)

            voted_watermark_path = os.path.join(WATERMARK_VOTED_DIR, "watermark_voted.txt")
            with open(voted_watermark_path, 'w', encoding='utf-8') as f:
                f.write("# Voted watermark sequence , one integer per line, range 0-255\n")
                for val in voted_watermark:
                    f.write(f"{val}\n")
            print(f"\n[Saved] Voted watermark: {voted_watermark_path}")

            from utils.eval_utils import read_original_watermark, compare_watermark_sequences
            from config import WATERMARK_PATH
            original_watermark = read_original_watermark(WATERMARK_PATH)
            if original_watermark:
                wm_cmp = compare_watermark_sequences(original_watermark, voted_watermark, "voted watermark")
                summary['original_vs_voted'] = wm_cmp

                print("\n" + "=" * 70)
                print("[Watermark sequence comparison]")
                print("=" * 70)
                print(f"  Original length: {wm_cmp['original_bits_len']} bits")
                print(f"  Voted length:    {wm_cmp['recovered_bits_len']} bits")
                print(f"  Matched:         {wm_cmp['matched_bits']} / {wm_cmp['total_bits']}")
                print(f"  Mismatched:      {wm_cmp['mismatched_bits']}")
                print(f"  Accuracy:        {wm_cmp['accuracy']:.2f}%")
                print(f"  BER:             {wm_cmp['ber']:.2f}%")

                if wm_cmp['mismatches']:
                    print(f"\n  First 10 mismatches:")
                    for idx, orig_val, voted_val in wm_cmp['mismatches'][:10]:
                        print(f"    bit {idx}: {orig_val} -> {voted_val}")
                    if len(wm_cmp['mismatches']) > 10:
                        print(f"    ... and {len(wm_cmp['mismatches']) - 10} more")
                else:
                    print(f"\n  Watermark sequences match perfectly.")
                print("=" * 70)

    if failed_geometries:
        print(f"\n[Inconsistencies] {len(failed_geometries)} geometry/ies with mismatches:")
        for i, item in enumerate(failed_geometries[:5]):
            print(f"  {i+1}. {item['shp_file']}, geom {item['geom_id']}, "
                  f"mismatched={item['mismatched_points']}, accuracy={item['accuracy']*100:.2f}%")
    else:
        print("\nAll watermarks match perfectly.")

    return summary


# ==========================================
# Map coordinate difference evaluation
# ==========================================

def evaluate_map_difference(shp_files: List[str],
                             source_root: str,
                             source_dir: str,
                             target_dir: str,
                             comparison_name: str) -> Dict:
    """
    Measure coordinate displacement between two sets of shapefiles.

    Args:
        shp_files: Source shapefile paths (used as reference).
        source_root: Source root directory.
        source_dir: Directory of the first (reference) map set.
        target_dir: Directory of the second (comparison) map set.
        comparison_name: Label for progress/summary output.

    Returns:
        Summary statistics dict.
    """
    print("\n" + "=" * 60)
    print(f"[Task] {comparison_name}")
    print("=" * 60)
    print(f"  Reference: {source_dir}")
    print(f"  Comparison: {target_dir}")

    all_stats = []
    failed_comparisons = []

    for shp_path in tqdm(shp_files, desc="Comparing maps"):
        try:
            target_shp_path = get_corresponding_shp_path(shp_path, target_dir, source_root)
            if not os.path.exists(target_shp_path):
                print(f"\n[Warning] Target not found: {target_shp_path}")
                continue

            gdf_source = read_shapefile(shp_path)
            gdf_target = read_shapefile(target_shp_path)

            for geom_idx, (row_source, row_target) in enumerate(zip(gdf_source.iterrows(), gdf_target.iterrows())):
                geom_source = row_source[1].geometry
                geom_target = row_target[1].geometry

                stats = compare_geometry_coords(geom_source, geom_target)
                if stats and stats["total_points"] > 0:
                    all_stats.append(stats)
                    if stats["max_error"] > 1.0:
                        failed_comparisons.append({
                            "shp_file": os.path.basename(shp_path),
                            "geom_id": geom_idx,
                            "max_error": stats["max_error"],
                            "mean_error": stats["mean_error"]
                        })

        except Exception as e:
            print(f"\n[Error] {os.path.basename(shp_path)}: {e}")
            continue

    summary = aggregate_geometry_stats(all_stats)
    print(format_geometry_stats(summary, f"[{comparison_name} — results]"))

    if failed_comparisons:
        print(f"\n[Large errors] {len(failed_comparisons)} geometry/ies exceed error threshold (>1.0):")
        for i, item in enumerate(failed_comparisons[:10]):
            print(f"  {i+1}. {item['shp_file']}, geom {item['geom_id']}, "
                  f"max={item['max_error']:.6e}, mean={item['mean_error']:.6e}")

    return summary


# ==========================================
# Full evaluation pipeline
# ==========================================

def run_full_evaluation():
    """
    Run the complete evaluation pipeline:
        1. Watermark consistency: embedded vs extracted.
        2. Map difference: original vs watermarked.
        3. Map difference: original vs recovered.
    """
    print("=" * 60)
    print("Watermark System Evaluation")
    print("=" * 60)

    print(f"\n[Scan] Searching for original shapefiles...")
    shp_files = find_shp_files(DATA_DIR)
    print(f"[Scan] Found {len(shp_files)} shapefile(s)")

    results = {}

    try:
        results["watermark_consistency"] = evaluate_watermark_consistency(
            shp_files=shp_files,
            source_root=DATA_DIR,
            embedded_dir=WATERMARK_EMBEDDED_DIR,
            extracted_dir=WATERMARK_EXTRACTED_DIR
        )
    except Exception as e:
        print(f"\n[Error] Watermark consistency evaluation failed: {e}")
        results["watermark_consistency"] = None

    try:
        results["original_vs_embedded"] = evaluate_map_difference(
            shp_files=shp_files,
            source_root=DATA_DIR,
            source_dir=DATA_DIR,
            target_dir=DATA_WATERMARKED_DIR,
            comparison_name="Original vs Watermarked"
        )
    except Exception as e:
        print(f"\n[Error] Original vs watermarked evaluation failed: {e}")
        results["original_vs_embedded"] = None

    try:
        results["original_vs_recovered"] = evaluate_map_difference(
            shp_files=shp_files,
            source_root=DATA_DIR,
            source_dir=DATA_DIR,
            target_dir=DATA_RECOVERED_DIR,
            comparison_name="Original vs Recovered"
        )
    except Exception as e:
        print(f"\n[Error] Original vs recovered evaluation failed: {e}")
        results["original_vs_recovered"] = None

    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)

    if results.get("watermark_consistency"):
        s = results["watermark_consistency"]
        print(f"\n[1. Watermark consistency and capacity]")
        print(f"  Total vertices:    {s.get('total_geom_vertices', 0)}")
        print(f"  Embedded vertices: {s.get('total_embedded_points', 0)}")
        print(f"  Total bits:        {s.get('total_embedded_bits', 0)}")
        print(f"  Embedding rate:    {s.get('embedding_rate', 0.0) * 100:.4f}%")
        print(f"  Bits/vertex:       {s.get('avg_bits_per_point', 0.0):.4f}")
        print(f"  Matched:           {s.get('matched_points', 0)}")
        print(f"  Mismatched:        {s.get('mismatched_points', 0)}")
        print(f"  Accuracy:          {s.get('overall_accuracy', 0.0) * 100:.4f}%")

    if results.get("original_vs_embedded"):
        s = results["original_vs_embedded"]
        print(f"\n[2. Original vs Watermarked]")
        print(f"  Points: {s['total_points']}, mean error: {s['mean_error']:.10e}, RMSE: {s['rmse']:.10e}")

    if results.get("original_vs_recovered"):
        s = results["original_vs_recovered"]
        print(f"\n[3. Original vs Recovered]")
        print(f"  Points: {s['total_points']}, mean error: {s['mean_error']:.10e}, RMSE: {s['rmse']:.10e}")

    print("\n" + "=" * 60)
    print("Evaluation finished")
    print("=" * 60)

    return results


if __name__ == "__main__":
    setup_logging("eval")
    results = run_full_evaluation()
