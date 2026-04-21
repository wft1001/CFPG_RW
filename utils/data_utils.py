# data_utils.py
# Data I/O utilities: SHP file reading, watermark saving, geometry saving

import os
import shutil
import geopandas as gpd
from typing import List, Tuple
from shapely.geometry import shape


# ==========================================
# SHP file reading
# ==========================================

def find_shp_files(directory_path: str) -> List[str]:
    """
    Recursively scan a directory for .shp files and return a sorted list of paths.

    Args:
        directory_path: root directory to search

    Returns:
        Sorted list of absolute .shp file paths

    Raises:
        FileNotFoundError: if the directory does not exist or no .shp files are found
    """
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    shp_files = []
    for root, dirs, files in os.walk(directory_path):
        for filename in files:
            if filename.endswith(".shp"):
                full_path = os.path.join(root, filename)
                shp_files.append(full_path)

    if not shp_files:
        raise FileNotFoundError(f"No .shp files found under {directory_path}")

    return sorted(shp_files)


def read_shapefile(shp_path: str) -> gpd.GeoDataFrame:
    """
    Read a single Shapefile into a GeoDataFrame.

    Args:
        shp_path: path to the .shp file

    Returns:
        GeoDataFrame

    Raises:
        FileNotFoundError / RuntimeError on failure
    """
    if not os.path.exists(shp_path):
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    try:
        gdf = gpd.read_file(shp_path)
        return gdf
    except Exception as e:
        raise RuntimeError(f"Failed to read shapefile: {shp_path}\nError: {e}")


# ==========================================
# Directory management
# ==========================================

def ensure_dir_exists(directory_path: str):
    """Create directory (and parents) if it does not already exist."""
    os.makedirs(directory_path, exist_ok=True)


def reset_dir(directory_path: str):
    """Remove and recreate a directory. WARNING: deletes all contents."""
    if os.path.exists(directory_path):
        print(f"[Warning] Clearing directory: {directory_path}")
        shutil.rmtree(directory_path)

    os.makedirs(directory_path)


def make_output_dir_for_shp(source_file_path: str,
                             base_output_dir: str,
                             source_root_dir: str,
                             overwrite: bool = True) -> str:
    """
    Create an output directory that mirrors the source file's relative path
    (directory only, not including the filename).

    Example:
        source_file_path: /data/Asia/kanto/city/building.shp
        source_root_dir:  /data
        base_output_dir:  /output
        returns:          /output/Asia/kanto/city/
    """
    relative_path = os.path.relpath(source_file_path, source_root_dir)
    relative_dir = os.path.dirname(relative_path)
    target_dir = os.path.join(base_output_dir, relative_dir) if relative_dir else base_output_dir

    try:
        os.makedirs(target_dir, exist_ok=overwrite)
    except FileExistsError:
        raise FileExistsError(f"[Protected] Directory exists and overwrite=False: {target_dir}")

    return target_dir


def make_output_dir_for_watermark(source_file_path: str,
                                   base_output_dir: str,
                                   source_root_dir: str,
                                   overwrite: bool = True) -> str:
    """
    Create an output directory for per-geometry watermark text files.
    A sub-folder named after the source file (without extension) is created.

    Example:
        source_file_path: /data/Asia/kanto/city/building.shp
        source_root_dir:  /data
        base_output_dir:  /output
        returns:          /output/Asia/kanto/city/building/
    """
    relative_path = os.path.relpath(source_file_path, source_root_dir)
    relative_path_no_ext = os.path.splitext(relative_path)[0]
    target_dir = os.path.join(base_output_dir, relative_path_no_ext)

    try:
        os.makedirs(target_dir, exist_ok=overwrite)
    except FileExistsError:
        raise FileExistsError(f"[Protected] Directory exists and overwrite=False: {target_dir}")

    return target_dir


def get_processed_shp_path(source_file_path: str,
                            base_output_dir: str,
                            source_root_dir: str) -> str:
    """
    Return the output path for a processed shapefile, preserving the original
    relative directory structure.

    Example:
        source_file_path: /data/Asia/kanto/city/building.shp
        returns:          /output/Asia/kanto/city/building.shp
    """
    save_folder = make_output_dir_for_shp(source_file_path, base_output_dir, source_root_dir, overwrite=True)
    file_name = os.path.basename(source_file_path)
    return os.path.join(save_folder, file_name)


def get_watermark_txt_path(source_file_path: str,
                            base_output_dir: str,
                            source_root_dir: str,
                            geom_id: int,
                            suffix: str = "watermark",
                            osm_id: str = None) -> str:
    """
    Return the output path for a per-geometry watermark text file.

    Naming: osm_<osm_id>_<suffix>.txt if osm_id is available,
            otherwise geom_<geom_id:04d>_<suffix>.txt.
    """
    save_folder = make_output_dir_for_watermark(source_file_path, base_output_dir, source_root_dir, overwrite=True)

    if osm_id and str(osm_id).lower() not in ['none', 'nan', '']:
        safe_osm_id = str(osm_id).replace('/', '_').replace('\\', '_')
        file_name = f"osm_{safe_osm_id}_{suffix}.txt"
    else:
        file_name = f"geom_{geom_id:04d}_{suffix}.txt"

    return os.path.join(save_folder, file_name)


# ==========================================
# Watermark saving and reading
# ==========================================

def save_watermark_bits(watermark_bits: List[int],
                        file_path: str,
                        header: str = None):
    """
    Save a watermark bit list to a text file.

    If the list contains only 0/1 integers, all bits are written as a single
    concatenated string; otherwise one value is written per line.
    """
    ensure_dir_exists(os.path.dirname(file_path))

    with open(file_path, 'w', encoding='utf-8') as f:
        if header:
            f.write(f"# {header}\n")

        if watermark_bits and isinstance(watermark_bits[0], int) and max(watermark_bits) <= 1:
            f.write(''.join(map(str, watermark_bits)) + '\n')
        else:
            for item in watermark_bits:
                f.write(f"{item}\n")


def save_watermark_with_metadata(watermark_data: List[dict],
                                  file_path: str,
                                  header: str = None):
    """
    Save watermark records with per-vertex metadata to a text file.

    Format per line:
        point_idx|part_idx|original_x,original_y|embedded_x,embedded_y|watermark_value|group_idx|i_big,j_big
    """
    ensure_dir_exists(os.path.dirname(file_path))

    with open(file_path, 'w', encoding='utf-8') as f:
        if header:
            f.write(f"# {header}\n")

        f.write("# Format: point_idx|part_idx|original_x,original_y|embedded_x,embedded_y|watermark_value|group_idx|big_cell_idx, i,j\n")

        for record in watermark_data:
            point_idx = record['point_idx']
            part_idx = record.get('part_idx', 0)
            orig_x, orig_y = record['original_coord']
            emb_x, emb_y = record['embedded_coord']
            watermark_value = record['watermark_value']
            group_idx = record.get('group_idx', -1)
            i_big = record.get('i_big', -1)
            j_big = record.get('j_big', -1)

            line = f"{point_idx}|{part_idx}|{orig_x:.16f},{orig_y:.16f}|{emb_x:.16f},{emb_y:.16f}|{watermark_value}|{group_idx}|{i_big},{j_big}\n"
            f.write(line)


def read_watermark_bits(file_path: str) -> List[int]:
    """
    Read a watermark bit list from a text file.

    Raises FileNotFoundError if the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Watermark file not found: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # skip comment lines
    lines = [line.strip() for line in content.split('\n') if line.strip() and not line.startswith('#')]

    if not lines:
        return []

    # single-line binary string
    if len(lines) == 1 and all(c in '01' for c in lines[0]):
        return [int(c) for c in lines[0]]

    # multi-line integer format
    watermark_bits = []
    for line in lines:
        try:
            watermark_bits.append(int(line))
        except ValueError:
            continue

    return watermark_bits


# ==========================================
# Shapefile saving
# ==========================================

def save_shapefile(gdf: gpd.GeoDataFrame,
                   output_path: str):
    """Save a GeoDataFrame to an ESRI Shapefile."""
    ensure_dir_exists(os.path.dirname(output_path))

    try:
        gdf.to_file(output_path, driver='ESRI Shapefile')
    except Exception as e:
        raise RuntimeError(f"Failed to save shapefile: {output_path}\nError: {e}")


def save_geometry_to_shapefile(geometries: list,
                                attributes: list,
                                output_path: str,
                                crs: str = None):
    """Save a list of Shapely geometries (with attribute dicts) to a Shapefile."""
    gdf = gpd.GeoDataFrame(attributes, geometry=geometries, crs=crs)
    save_shapefile(gdf, output_path)


# ==========================================
# Batch processing helpers
# ==========================================

def get_all_output_paths(source_shp: str,
                          base_watermark_dir: str,
                          base_shp_dir: str,
                          source_root_dir: str,
                          geom_id: int,
                          watermark_suffix: str) -> Tuple[str, str]:
    """
    Return the watermark text path and output shapefile path for a single geometry.

    Returns:
        (watermark_txt_path, output_shp_path)
    """
    watermark_path = get_watermark_txt_path(
        source_shp, base_watermark_dir, source_root_dir, geom_id, watermark_suffix
    )
    shp_path = get_processed_shp_path(source_shp, base_shp_dir, source_root_dir)
    return watermark_path, shp_path
