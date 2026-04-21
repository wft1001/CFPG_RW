# embed.py
# Watermark embedding entry point

import os
import sys
from tqdm import tqdm
import geopandas as gpd
from utils.data_utils import get_watermark_txt_path
from config import (
    DATA_DIR, WATERMARK_PATH,
    DATA_WATERMARKED_DIR, WATERMARK_EMBEDDED_DIR, setup_logging,
    PARAMS, DEBUG
)
from utils.data_utils import (
    find_shp_files, read_shapefile, save_shapefile,
    reset_dir, save_watermark_with_metadata
)
from utils.shp_utils import get_coords_from_geom, reconstruct_geometry
from utils.embed_utils import embed_geometry_watermark
from utils.watermark_utils import load_watermark_sequence
from utils.data_utils import get_processed_shp_path


def embed_single_shapefile(shp_path: str,
                            output_shp_dir: str,
                            output_watermark_dir: str,
                            source_root_dir: str,
                            params) -> dict:
    """
    Embed watermarks into all geometry features of a single shapefile.

    Args:
        shp_path: Source shapefile path.
        output_shp_dir: Root directory for the watermarked shapefile output.
        output_watermark_dir: Root directory for per-geometry watermark text files.
        source_root_dir: Source root (used to preserve the relative directory structure).
        params: WatermarkParams object.

    Returns:
        Stats dict with keys: total_geoms, total_points, total_embedded, total_skipped.
    """
    gdf = read_shapefile(shp_path)

    stats = {
        "total_geoms": 0,
        "total_points": 0,
        "total_embedded": 0,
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

        embedded_parts = []
        all_watermark_metadata = []

        for part_idx, part_coords in enumerate(coords_list):
            stats["total_points"] += len(part_coords)

            embedded_coords, watermark_bits, embed_stats, watermark_metadata = embed_geometry_watermark(
                part_coords, params
            )
            embedded_parts.append(embedded_coords)

            for metadata in watermark_metadata:
                metadata['part_idx'] = part_idx
                all_watermark_metadata.append(metadata)

            stats["total_embedded"] += embed_stats["embedded"]
            stats["total_skipped"] += embed_stats["skipped"]

        new_geom = reconstruct_geometry(embedded_parts, geom.geom_type)
        new_geometries.append(new_geom)
        new_attributes.append(dict(row.drop('geometry')))

        osm_id = row.get('osm_id', None)
        if DEBUG:
            print(f"  [DEBUG] Geometry {geom_idx} (OSM_ID: {osm_id}):")
            print(f"    points: {stats['total_points']}, embedded: {embed_stats['embedded']}, skipped: {embed_stats['skipped']}")

        if all_watermark_metadata:
            watermark_path = get_watermark_txt_path(
                shp_path, output_watermark_dir, source_root_dir,
                geom_idx, "watermark_embedded", osm_id=osm_id
            )
            save_watermark_with_metadata(
                all_watermark_metadata, watermark_path,
                header=f"ShapeFile: {os.path.basename(shp_path)}, Geometry ID: {geom_idx}"
            )

    new_gdf = gpd.GeoDataFrame(new_attributes, geometry=new_geometries, crs=gdf.crs)
    output_shp_path = get_processed_shp_path(shp_path, output_shp_dir, source_root_dir)
    save_shapefile(new_gdf, output_shp_path)

    return stats


def embed_all_shapefiles(data_dir: str,
                          output_shp_dir: str,
                          output_watermark_dir: str,
                          params):
    """
    Batch-embed watermarks into all shapefiles under data_dir.

    Args:
        data_dir: Source data root directory.
        output_shp_dir: Root directory for watermarked shapefile output.
        output_watermark_dir: Root directory for per-geometry watermark text files.
        params: WatermarkParams object.

    Returns:
        Global statistics dict.
    """
    print("=" * 60)
    print("Watermark Embedding")
    print("=" * 60)
    load_watermark_sequence()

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
        "total_embedded": 0,
        "total_skipped": 0,
        "failed_files": []
    }

    print(f"\n[Embed] Starting watermark embedding...")
    for shp_path in tqdm(shp_files, desc="Progress"):
        stats = embed_single_shapefile(
            shp_path, output_shp_dir, output_watermark_dir, data_dir, params
        )
        global_stats["total_geoms"] += stats["total_geoms"]
        global_stats["total_points"] += stats["total_points"]
        global_stats["total_embedded"] += stats["total_embedded"]
        global_stats["total_skipped"] += stats["total_skipped"]

    print("\n" + "=" * 60)
    print("Embedding complete — Summary")
    print("=" * 60)
    print(f"  Files processed:  {global_stats['total_files']}")
    print(f"  Files succeeded:  {global_stats['total_files'] - len(global_stats['failed_files'])}")
    print(f"  Files failed:     {len(global_stats['failed_files'])}")
    print(f"  Total geometries: {global_stats['total_geoms']}")
    print(f"  Total vertices:   {global_stats['total_points']}")
    print(f"  Embedded:         {global_stats['total_embedded']}")
    print(f"  Skipped:          {global_stats['total_skipped']}")

    total_processed = global_stats['total_embedded'] + global_stats['total_skipped']
    if total_processed > 0:
        embed_rate = 100 * global_stats['total_embedded'] / total_processed
        print(f"  Embedding rate:   {embed_rate:.2f}%")

    if global_stats['failed_files']:
        print(f"\n[Failed files]:")
        for shp_path, error in global_stats['failed_files']:
            print(f"  - {os.path.basename(shp_path)}: {error}")

    print("\n" + "=" * 60)
    print("Embedding finished")
    print("=" * 60)

    return global_stats


if __name__ == "__main__":
    setup_logging("embed")
    embed_all_shapefiles(
        data_dir=DATA_DIR,
        output_shp_dir=DATA_WATERMARKED_DIR,
        output_watermark_dir=WATERMARK_EMBEDDED_DIR,
        params=PARAMS
    )
