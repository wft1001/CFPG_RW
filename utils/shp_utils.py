# shp_utils.py
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, LineString, MultiPolygon, MultiLineString
import os
from shapely.ops import orient

from config import DEBUG


def get_coords_from_geom(geom):
    """Extract coordinate lists from a Shapely geometry object.

    Returns a list of coordinate lists (one per part/ring).
    Polygons are orientation-normalized (counter-clockwise) and the
    closing duplicate vertex is removed.
    """
    coords_list = []
    if geom is None or geom.is_empty:
        return []

    # Force orientation normalization , counter-clockwise, sign=1.0
    if geom.geom_type in ['Polygon', 'MultiPolygon']:
        geom = orient(geom, sign=1.0)

    # Polygon
    if geom.geom_type == 'Polygon':
        raw_coords = list(geom.exterior.coords)
        if len(raw_coords) > 1 and raw_coords[0] == raw_coords[-1]:
            coords_list.append(raw_coords[:-1])  # remove closing duplicate
        else:
            coords_list.append(raw_coords)

    # MultiPolygon
    elif geom.geom_type == 'MultiPolygon':
        for part in geom.geoms:
            raw_coords = list(part.exterior.coords)
            if len(raw_coords) > 1 and raw_coords[0] == raw_coords[-1]:
                coords_list.append(raw_coords[:-1])
            else:
                coords_list.append(raw_coords)

    # LineString / MultiLineString
    elif geom.geom_type == 'LineString':
        coords_list.append(list(geom.coords))
    elif geom.geom_type == 'MultiLineString':
        for part in geom.geoms:
            coords_list.append(list(part.coords))

    return coords_list


def reconstruct_geometry(coords_list, geom_type_str):
    """Reconstruct a Shapely geometry from a processed coordinate list."""
    if not coords_list:
        return None

    if 'Polygon' in geom_type_str:
        parts = []
        for part_coords in coords_list:
            if DEBUG:
                print(f"Polygon part_coords: {part_coords}")
            if len(part_coords) > 0:
                # ensure polygon is closed
                if not np.array_equal(part_coords[0], part_coords[-1]):
                    fixed_coords = list(part_coords) + [part_coords[0]]
                else:
                    fixed_coords = part_coords
                if DEBUG:
                    print(f"Fixed Polygon coords: {fixed_coords}")
                parts.append(Polygon(fixed_coords))
                if DEBUG:
                    print(f"Created Polygon: {Polygon(fixed_coords)}")
        return MultiPolygon(parts) if geom_type_str == 'MultiPolygon' else parts[0]

    elif 'Line' in geom_type_str:
        parts = []
        for part_coords in coords_list:
            if DEBUG:
                print(f"LineString part_coords: {part_coords}")
            parts.append(LineString(part_coords))
            if DEBUG:
                print(f"Created LineString: {parts[coords_list.index(part_coords)]}")
        return MultiLineString(parts) if geom_type_str == 'MultiLineString' else parts[0]

    return None


def save_shapefile(gdf, output_path):
    """Save a GeoDataFrame to an ESRI Shapefile."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        gdf.to_file(output_path, driver='ESRI Shapefile')
    except Exception as e:
        raise RuntimeError(f"Failed to save shapefile: {output_path}\nError: {e}")
