# extract.py
# Watermark extraction and coordinate recovery entry point

import os
import sys
from tqdm import tqdm
import geopandas as gpd

from config import (
    DATA_WATERMARKED_DIR,
    DATA_RECOVERED_DIR, WATERMARK_EXTRACTED_DIR, setup_logging,
    PARAMS
)
from utils.data_utils import (
    find_shp_files, read_shapefile, save_shapefile,
    save_watermark_bits, reset_dir, save_watermark_with_metadata
)
from utils.shp_utils import get_coords_from_geom, reconstruct_geometry
from utils.extract_utils import extract_geometry_watermark
from utils.data_utils import get_watermark_txt_path


def extract_single_shapefile(shp_path: str,
                              output_shp_dir: str,
                              output_watermark_dir: str,
                              source_root_dir: str,
                              params) -> dict:
    """
    Extract watermarks and recover coordinates for all features in a single shapefile.

    Args:
        shp_path: Watermarked shapefile path.
        output_shp_dir: Root directory for the recovered shapefile output.
        output_watermark_dir: Root directory for per-geometry extracted watermark files.
        source_root_dir: Source root (preserves relative directory structure).
        params: WatermarkParams object.

    Returns:
        Stats dict with keys: total_geoms, total_points, total_extracted, total_skipped.
    """
    gdf = read_shapefile(shp_path)

    stats = {
        "total_geoms": 0,
        "total_points": 0,
        "total_extracted": 0,
        "total_skipped": 0
    }

    new_geometries = []
    new_attributes = []

    for geom_idx, row in gdf.iterrows():
        geom = row.geometry
        stats["total_geoms"] += 1

        coords_list = get_coords_from_geom(geom)

        if not coords_list:
            new_geometries.append(geom)
            new_attributes.append(dict(row.drop('geometry')))
            continue

        recovered_parts = []
        all_watermark_bits = []
        all_watermark_metadata = []

        for part_idx, part_coords in enumerate(coords_list):
            stats["total_points"] += len(part_coords)

            recovered_coords, watermark_bits, extract_stats, watermark_metadata = extract_geometry_watermark(
                part_coords, params
            )

            recovered_parts.append(recovered_coords)
            all_watermark_bits.extend(watermark_bits)

            for metadata in watermark_metadata:
                metadata['part_idx'] = part_idx
                all_watermark_metadata.append(metadata)

            stats["total_extracted"] += extract_stats["extracted"]
            stats["total_skipped"] += extract_stats["skipped"]

        new_geom = reconstruct_geometry(recovered_parts, geom.geom_type)
        new_geometries.append(new_geom)
        new_attributes.append(dict(row.drop('geometry')))

        osm_id = row.get('osm_id', None)
        if all_watermark_metadata:
            watermark_path = get_watermark_txt_path(
                shp_path, output_watermark_dir, source_root_dir,
                geom_idx, "watermark_extracted", osm_id=osm_id
            )
            save_watermark_with_metadata(
                all_watermark_metadata, watermark_path,
                header=f"ShapeFile: {os.path.basename(shp_path)}, Geometry ID: {geom_idx}"
            )

    new_gdf = gpd.GeoDataFrame(new_attributes, geometry=new_geometries, crs=gdf.crs)

    from utils.data_utils import get_processed_shp_path
    output_shp_path = get_processed_shp_path(shp_path, output_shp_dir, source_root_dir)
    save_shapefile(new_gdf, output_shp_path)

    return stats


def extract_all_shapefiles(data_dir: str,
                            output_shp_dir: str,
                            output_watermark_dir: str,
                            params):
    """
    Batch-extract watermarks and recover coordinates from all shapefiles under data_dir.

    Args:
        data_dir: Root directory containing watermarked shapefiles.
        output_shp_dir: Root directory for recovered shapefile output.
        output_watermark_dir: Root directory for extracted watermark files.
        params: WatermarkParams object.

    Returns:
        Global statistics dict.
    """
    print("=" * 60)
    print("Watermark Extraction and Coordinate Recovery")
    print("=" * 60)

    print(f"\n[Init] Preparing output directories...")
    reset_dir(output_shp_dir)
    reset_dir(output_watermark_dir)

    print(f"\n[Scan] Searching for shapefiles...")
    shp_files = find_shp_files(data_dir)
    print(f"[Scan] Found {len(shp_files)} shapefile(s)")

    global_stats = {
        "total_files": len(shp_files),
        "total_geoms": 0,
        "total_points": 0,
        "total_extracted": 0,
        "total_skipped": 0,
        "failed_files": []
    }

    print(f"\n[Extract] Starting watermark extraction...")
    for shp_path in tqdm(shp_files, desc="Progress"):
        try:
            stats = extract_single_shapefile(
                shp_path, output_shp_dir, output_watermark_dir, data_dir, params
            )
            global_stats["total_geoms"] += stats["total_geoms"]
            global_stats["total_points"] += stats["total_points"]
            global_stats["total_extracted"] += stats["total_extracted"]
            global_stats["total_skipped"] += stats["total_skipped"]

        except Exception as e:
            print(f"\n[Error] Failed to process: {shp_path}")
            print(f"        {e}")
            global_stats["failed_files"].append((shp_path, str(e)))
            continue

    print("\n" + "=" * 60)
    print("Extraction complete — Summary")
    print("=" * 60)
    print(f"  Files processed:  {global_stats['total_files']}")
    print(f"  Files succeeded:  {global_stats['total_files'] - len(global_stats['failed_files'])}")
    print(f"  Files failed:     {len(global_stats['failed_files'])}")
    print(f"  Total geometries: {global_stats['total_geoms']}")
    print(f"  Total vertices:   {global_stats['total_points']}")
    print(f"  Extracted:        {global_stats['total_extracted']}")
    print(f"  Skipped:          {global_stats['total_skipped']}")

    total_processed = global_stats['total_extracted'] + global_stats['total_skipped']
    if total_processed > 0:
        extract_rate = 100 * global_stats['total_extracted'] / total_processed
        print(f"  Extraction rate:  {extract_rate:.2f}%")

    if global_stats['failed_files']:
        print(f"\n[Failed files]:")
        for shp_path, error in global_stats['failed_files']:
            print(f"  - {os.path.basename(shp_path)}: {error}")

    print("\n" + "=" * 60)
    print("Extraction finished")
    print("=" * 60)

    return global_stats


if __name__ == "__main__":
    setup_logging("extract")
    extract_all_shapefiles(
        data_dir=DATA_WATERMARKED_DIR,
        output_shp_dir=DATA_RECOVERED_DIR,
        output_watermark_dir=WATERMARK_EXTRACTED_DIR,
        params=PARAMS
    )
