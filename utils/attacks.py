import random
import geopandas as gpd
from shapely.geometry import Polygon, LineString, MultiPolygon, MultiLineString

# ==========================================
# Attack parameter configuration list , 42 attack variants
# ==========================================
ATTACKS = [
    # ===== 0. RST attacks =====
    # Translation: params = , dx, dy
    {"name": "translation_100",    "type": "translation", "params": (100.0, 100.0)},
    {"name": "translation_neg100", "type": "translation", "params": (-100.0, -100.0)},
    {"name": "translation_mixed",  "type": "translation", "params": (-100.0, 50.0)},

    # Scaling: params = , xfact, yfact, origin=, 0,0
    {"name": "scale_0.5", "type": "scaling", "params": (0.5, 0.5)},
    {"name": "scale_0.8", "type": "scaling", "params": (0.8, 0.8)},
    {"name": "scale_1.2", "type": "scaling", "params": (1.2, 1.2)},
    {"name": "scale_2.0", "type": "scaling", "params": (2.0, 2.0)},

    # Rotation: params = angle , degrees, origin=, 0,0
    {"name": "rotation_5",   "type": "rotation", "params": 5.0},
    {"name": "rotation_45",  "type": "rotation", "params": 45.0},
    {"name": "rotation_90",  "type": "rotation", "params": 90.0},
    {"name": "rotation_180", "type": "rotation", "params": 180.0},

    # Combined RST: scale×1.5 → rotate 30° → translate, -50, 30
    {"name": "rst_combined", "type": "rst_combined",
     "params": {"scale": 1.5, "angle": 30.0, "dx": -50.0, "dy": 30.0}},

    # ===== 1. Data structure editing =====
    # Feature reorder: params = random seed
    {"name": "feature_reorder", "type": "feature_reorder", "params": 42},
    # Vertex reverse: params = None
    {"name": "vertex_reverse",  "type": "vertex_reverse",  "params": None},

    # ===== 2. Vertex insertion/deletion attacks =====
    # Vertex deletion: params = deletion ratio , 0~1
    {"name": "vertex_delete_10", "type": "vertex_delete", "params": 0.1},
    {"name": "vertex_delete_30", "type": "vertex_delete", "params": 0.3},
    {"name": "vertex_delete_50", "type": "vertex_delete", "params": 0.5},
    # Vertex insertion: params = insertion ratio , midpoints of random edges
    {"name": "vertex_add_10", "type": "vertex_add", "params": 0.1},
    {"name": "vertex_add_30", "type": "vertex_add", "params": 0.3},

    # ===== 3. Simplification attack , Douglas-Peucker =====
    # params = tolerance , scale-dependent
    {"name": "simplify_1", "type": "simplify", "params": 1.0},
    {"name": "simplify_5", "type": "simplify", "params": 5.0},

    # ===== 4. Cropping attacks =====
    {"name": "cropping_center_50",      "type": "cropping", "params": ('center', 0.5)},
    {"name": "cropping_top_25",         "type": "cropping", "params": ('top', 0.25)},
    {"name": "cropping_bottom_25",      "type": "cropping", "params": ('bottom', 0.25)},
    {"name": "cropping_left_25",        "type": "cropping", "params": ('left', 0.25)},
    {"name": "cropping_right_25",       "type": "cropping", "params": ('right', 0.25)},
    {"name": "cropping_topleft_25",     "type": "cropping", "params": ('topleft', 0.25)},
    {"name": "cropping_topright_25",    "type": "cropping", "params": ('topright', 0.25)},
    {"name": "cropping_bottomleft_25",  "type": "cropping", "params": ('bottomleft', 0.25)},
    {"name": "cropping_bottomright_25", "type": "cropping", "params": ('bottomright', 0.25)},

    # ===== 5. Uniform noise attacks =====
    # params = {"noise_level": float}
    # Geographic reference: 1e-10 deg ≈ 0.00001 m, 1e-7 deg ≈ 0.01 m, 1e-6 deg ≈ 0.1 m, 1e-5 deg ≈ 1 m
    {"name": "noise_1e-5",  "type": "noise", "params": {"noise_level": 1e-5}},
    {"name": "noise_1e-6",  "type": "noise", "params": {"noise_level": 1e-6}},
    {"name": "noise_1e-7",  "type": "noise", "params": {"noise_level": 1e-7}},
    {"name": "noise_1e-8",  "type": "noise", "params": {"noise_level": 1e-8}},
    {"name": "noise_1e-9",  "type": "noise", "params": {"noise_level": 1e-9}},
    {"name": "noise_1e-10", "type": "noise", "params": {"noise_level": 1e-10}},

    # ===== 6. Gaussian noise attacks =====
    # params = {"noise_level": float}, noise_level is the standard deviation
    {"name": "gaussian_noise_1e-5",  "type": "gaussian_noise", "params": {"noise_level": 1e-5}},
    {"name": "gaussian_noise_1e-6",  "type": "gaussian_noise", "params": {"noise_level": 1e-6}},
    {"name": "gaussian_noise_1e-7",  "type": "gaussian_noise", "params": {"noise_level": 1e-7}},
    {"name": "gaussian_noise_1e-8",  "type": "gaussian_noise", "params": {"noise_level": 1e-8}},
    {"name": "gaussian_noise_1e-9",  "type": "gaussian_noise", "params": {"noise_level": 1e-9}},
    {"name": "gaussian_noise_1e-10", "type": "gaussian_noise", "params": {"noise_level": 1e-10}},
]


# ==========================================
# Helper functions
# ==========================================

def reverse_geom(geom):
    """Recursively reverse the vertex order of a geometry."""
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type == 'LineString':
        return LineString(list(geom.coords)[::-1])
    elif geom.geom_type == 'Polygon':
        ext = list(geom.exterior.coords)[::-1]
        ints = [list(i.coords)[::-1] for i in geom.interiors]
        return Polygon(ext, ints)
    elif geom.geom_type == 'MultiLineString':
        return MultiLineString([reverse_geom(g) for g in geom.geoms])
    elif geom.geom_type == 'MultiPolygon':
        return MultiPolygon([reverse_geom(g) for g in geom.geoms])
    return geom


def _noise_coords(coords, rng, noise_level):
    """Apply uniform random noise to each point in a coordinate sequence."""
    return [
        (x + rng.uniform(-noise_level, noise_level),
         y + rng.uniform(-noise_level, noise_level))
        for x, y in coords
    ]


def noise_geom(geom, rng, noise_level):
    """Recursively apply uniform random noise to all vertices of a geometry."""
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type == 'LineString':
        return LineString(_noise_coords(list(geom.coords), rng, noise_level))
    elif geom.geom_type == 'Polygon':
        ext = _noise_coords(list(geom.exterior.coords), rng, noise_level)
        # ensure polygon remains closed
        if ext and ext[0] != ext[-1]:
            ext[-1] = ext[0]
        ints = []
        for ring in geom.interiors:
            ic = _noise_coords(list(ring.coords), rng, noise_level)
            if ic and ic[0] != ic[-1]:
                ic[-1] = ic[0]
            ints.append(ic)
        return Polygon(ext, ints)
    elif geom.geom_type == 'MultiLineString':
        return MultiLineString([noise_geom(g, rng, noise_level) for g in geom.geoms])
    elif geom.geom_type == 'MultiPolygon':
        return MultiPolygon([noise_geom(g, rng, noise_level) for g in geom.geoms])
    return geom


def _gaussian_noise_coords(coords, rng, noise_level):
    """Apply Gaussian random noise to each point in a coordinate sequence."""
    return [
        (x + rng.normal(0, noise_level),
         y + rng.normal(0, noise_level))
        for x, y in coords
    ]


def gaussian_noise_geom(geom, rng, noise_level):
    """Recursively apply Gaussian random noise to all vertices of a geometry."""
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type == 'LineString':
        return LineString(_gaussian_noise_coords(list(geom.coords), rng, noise_level))
    elif geom.geom_type == 'Polygon':
        ext = _gaussian_noise_coords(list(geom.exterior.coords), rng, noise_level)
        # ensure polygon remains closed
        if ext and ext[0] != ext[-1]:
            ext[-1] = ext[0]
        ints = []
        for ring in geom.interiors:
            ic = _gaussian_noise_coords(list(ring.coords), rng, noise_level)
            if ic and ic[0] != ic[-1]:
                ic[-1] = ic[0]
            ints.append(ic)
        return Polygon(ext, ints)
    elif geom.geom_type == 'MultiLineString':
        return MultiLineString([gaussian_noise_geom(g, rng, noise_level) for g in geom.geoms])
    elif geom.geom_type == 'MultiPolygon':
        return MultiPolygon([gaussian_noise_geom(g, rng, noise_level) for g in geom.geoms])
    return geom


def add_vertices_geom(geom, ratio):
    """Insert midpoints into randomly selected edges, adding approximately ratio×N new vertices."""
    if geom is None or geom.is_empty:
        return geom
    random.seed(42)

    def insert_midpoints(coords, ratio):
        n = len(coords)
        if n < 2:
            return coords
        n_insert = max(1, int((n - 1) * ratio))
        indices = sorted(random.sample(range(n - 1), min(n_insert, n - 1)))
        indices_set = set(indices)
        new_coords = []
        for i in range(n - 1):
            new_coords.append(coords[i])
            if i in indices_set:
                mid = ((coords[i][0] + coords[i + 1][0]) / 2,
                       (coords[i][1] + coords[i + 1][1]) / 2)
                new_coords.append(mid)
        new_coords.append(coords[-1])
        return new_coords

    if geom.geom_type == 'LineString':
        coords = list(geom.coords)
        return LineString(insert_midpoints(coords, ratio))
    elif geom.geom_type == 'Polygon':
        ext = list(geom.exterior.coords)
        new_ext = insert_midpoints(ext, ratio)
        new_ints = [insert_midpoints(list(i.coords), ratio) for i in geom.interiors]
        return Polygon(new_ext, new_ints)
    elif geom.geom_type == 'MultiLineString':
        return MultiLineString([add_vertices_geom(g, ratio) for g in geom.geoms])
    elif geom.geom_type == 'MultiPolygon':
        return MultiPolygon([add_vertices_geom(g, ratio) for g in geom.geoms])
    return geom


def delete_vertices_geom(geom, ratio):
    """Randomly delete interior (non-endpoint) vertices from a geometry."""
    if geom is None or geom.is_empty:
        return geom
    random.seed(42)

    if geom.geom_type == 'LineString':
        coords = list(geom.coords)
        if len(coords) > 2:
            mid = coords[1:-1]
            k = max(1, int(len(mid) * (1 - ratio)))
            kept = sorted(random.sample(list(enumerate(mid)), k), key=lambda x: x[0])
            coords = [coords[0]] + [x[1] for x in kept] + [coords[-1]]
            return LineString(coords)
        return geom

    elif geom.geom_type == 'Polygon':
        coords = list(geom.exterior.coords)
        if len(coords) > 4:
            mid = coords[:-1]
            k = max(3, int(len(mid) * (1 - ratio)))
            kept = sorted(random.sample(list(enumerate(mid)), k), key=lambda x: x[0])
            new_coords = [x[1] for x in kept]
            new_coords.append(new_coords[0])
            new_ints = []
            for inter in geom.interiors:
                icoords = list(inter.coords)
                if len(icoords) > 4:
                    imid = icoords[:-1]
                    ik = max(3, int(len(imid) * (1 - ratio)))
                    ikept = sorted(random.sample(list(enumerate(imid)), ik), key=lambda x: x[0])
                    inew_coords = [x[1] for x in ikept]
                    inew_coords.append(inew_coords[0])
                    new_ints.append(inew_coords)
                else:
                    new_ints.append(icoords)
            return Polygon(new_coords, new_ints)
        return geom

    elif geom.geom_type == 'MultiLineString':
        return MultiLineString([delete_vertices_geom(g, ratio) for g in geom.geoms])
    elif geom.geom_type == 'MultiPolygon':
        return MultiPolygon([delete_vertices_geom(g, ratio) for g in geom.geoms])

    return geom


# ==========================================
# Core attack dispatcher
# ==========================================

def apply_attack(gdf: gpd.GeoDataFrame, attack_type: str, params) -> gpd.GeoDataFrame:
    """Apply a named geometric attack to a GeoDataFrame."""
    attacked_gdf = gdf.copy()

    if attack_type == 'translation':
        dx, dy = params
        attacked_gdf.geometry = attacked_gdf.geometry.translate(xoff=dx, yoff=dy)

    elif attack_type == 'scaling':
        xfact, yfact = params
        attacked_gdf.geometry = attacked_gdf.geometry.scale(xfact=xfact, yfact=yfact, origin=(0, 0))

    elif attack_type == 'rotation':
        angle = params
        attacked_gdf.geometry = attacked_gdf.geometry.rotate(angle=angle, origin=(0, 0))

    elif attack_type == 'rst_combined':
        # order: scale → rotate → translate , standard RST combined attack
        s = params['scale']
        a = params['angle']
        dx, dy = params['dx'], params['dy']
        attacked_gdf.geometry = attacked_gdf.geometry.scale(xfact=s, yfact=s, origin=(0, 0))
        attacked_gdf.geometry = attacked_gdf.geometry.rotate(angle=a, origin=(0, 0))
        attacked_gdf.geometry = attacked_gdf.geometry.translate(xoff=dx, yoff=dy)

    elif attack_type == 'feature_reorder':
        attacked_gdf = attacked_gdf.sample(frac=1, random_state=params).reset_index(drop=True)

    elif attack_type == 'vertex_reverse':
        attacked_gdf.geometry = attacked_gdf.geometry.apply(reverse_geom)

    elif attack_type == 'vertex_delete':
        ratio = params
        attacked_gdf.geometry = attacked_gdf.geometry.apply(
            lambda g: delete_vertices_geom(g, ratio)
        )

    elif attack_type == 'vertex_add':
        ratio = params
        attacked_gdf.geometry = attacked_gdf.geometry.apply(
            lambda g: add_vertices_geom(g, ratio)
        )

    elif attack_type == 'simplify':
        tolerance = params
        attacked_gdf.geometry = attacked_gdf.geometry.simplify(tolerance, preserve_topology=True)

    elif attack_type == 'cropping':
        anchor, ratio = params
        minx, miny, maxx, maxy = attacked_gdf.total_bounds
        map_w, map_h = maxx - minx, maxy - miny

        if anchor == 'center':
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            w, h = map_w * ratio, map_h * ratio
            bounds = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        elif anchor == 'top':
            h = map_h * ratio
            bounds = (minx, maxy - h, maxx, maxy)
        elif anchor == 'bottom':
            h = map_h * ratio
            bounds = (minx, miny, maxx, miny + h)
        elif anchor == 'left':
            w = map_w * ratio
            bounds = (minx, miny, minx + w, maxy)
        elif anchor == 'right':
            w = map_w * ratio
            bounds = (maxx - w, miny, maxx, maxy)
        elif anchor == 'topleft':
            w, h = map_w * ratio, map_h * ratio
            bounds = (minx, maxy - h, minx + w, maxy)
        elif anchor == 'topright':
            w, h = map_w * ratio, map_h * ratio
            bounds = (maxx - w, maxy - h, maxx, maxy)
        elif anchor == 'bottomleft':
            w, h = map_w * ratio, map_h * ratio
            bounds = (minx, miny, minx + w, miny + h)
        elif anchor == 'bottomright':
            w, h = map_w * ratio, map_h * ratio
            bounds = (maxx - w, miny, maxx, miny + h)
        else:
            raise ValueError(f"Unknown cropping anchor: {anchor}")

        def get_bbox_center(geom):
            if geom is None or geom.is_empty:
                return None
            bx0, by0, bx1, by1 = geom.bounds
            return ((bx0 + bx1) / 2, (by0 + by1) / 2)

        def point_in_bounds(point, b):
            if point is None:
                return False
            return b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]

        attacked_gdf['_bbox_center'] = attacked_gdf.geometry.apply(get_bbox_center)
        attacked_gdf['_in_bounds'] = attacked_gdf['_bbox_center'].apply(
            lambda c: point_in_bounds(c, bounds)
        )
        before_count = len(attacked_gdf)
        attacked_gdf = attacked_gdf[attacked_gdf['_in_bounds']].copy()
        attacked_gdf = attacked_gdf.drop(columns=['_bbox_center', '_in_bounds'])
        attacked_gdf = attacked_gdf[~attacked_gdf.is_empty].reset_index(drop=True)

        after_count = len(attacked_gdf)
        if after_count == 0 and before_count > 0:
            print(f"    Warning: 0 features remain after cropping (was {before_count}), bounds={bounds}")

    elif attack_type == 'noise':
        import numpy as np
        noise_level = params['noise_level']
        rng = np.random.RandomState(42)
        attacked_gdf.geometry = attacked_gdf.geometry.apply(
            lambda g: noise_geom(g, rng, noise_level)
        )

    elif attack_type == 'gaussian_noise':
        import numpy as np
        noise_level = params['noise_level']
        rng = np.random.RandomState(42)
        attacked_gdf.geometry = attacked_gdf.geometry.apply(
            lambda g: gaussian_noise_geom(g, rng, noise_level)
        )

    else:
        raise ValueError(f"Unknown attack type: {attack_type}")

    return attacked_gdf
