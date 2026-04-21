# eval_utils.py , enhanced
# Evaluation utilities: watermark comparison, map-difference computation, and visualization debugging

import os
import math
import numpy as np
from typing import List, Tuple, Dict, Optional
from shapely.geometry import Point
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle

# Font settings for multilingual rendering
plt.rcParams['axes.unicode_minus'] = False
try:
    plt.rcParams['font.family'] = ['sans-serif']
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial', 'DejaVu Sans']
except Exception as e:
    print(f"Font setup warning: {e}")


# ==========================================
# Watermark file loading and comparison
# ==========================================

def read_original_watermark(watermark_path: str) -> Optional[List[int]]:
    """
    Function: Read original watermark file
    
    Supported formats:
        1. Numeric format: one integer per line (0-255)
        2. Binary string format: 256 characters of '0' or '1'
    
    Outputs:
        List[int]: Watermark value list (0-255); returns None on failure
    """
    if not os.path.exists(watermark_path):
        print(f"[Warning] Watermark file not found: {watermark_path}")
        return None
    
    try:
        with open(watermark_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        # Remove comments and blank lines
        lines = [line.strip() for line in content.split('\n') 
                if line.strip() and not line.startswith('#')]
        
        if not lines:
            return None
        
        # Detect format
        first_line = lines[0]
        
        # Format 1: binary string , 256 chars
        if all(c in '01' for c in first_line):
            # Convert to byte values
            watermark = []
            for i in range(0, len(first_line), 8):
                if i + 8 <= len(first_line):
                    byte_str = first_line[i:i+8]
                    watermark.append(int(byte_str, 2))
            return watermark
        
        # Format 2: numeric list
        watermark = []
        for line in lines:
            try:
                val = int(line)
                if 0 <= val <= 255:
                    watermark.append(val)
                else:
                    print(f"[Warning] Watermark value out of range: {val}")
            except ValueError:
                print(f"[Warning] Failed to parse watermark value: {line}")
        
        return watermark if watermark else None
        
    except Exception as e:
        print(f"[Error] Failed to read watermark file: {e}")
        return None


def compare_watermark_sequences(original: List[int], recovered: List[int], 
                               sequence_name: str = "watermark") -> Dict:
    """
    Function: watermarkconsistent ()
    
    Inputs:
        original: originalwatermark ()
        recovered: recoveredwatermark ()
        sequence_name: （）
        
    Outputs:
        dict: {
            'total_bits': ,
            'matched_bits': matched,
            'mismatched_bits': mismatched,
            'ber':  (Bit Error Rate),
            'accuracy': accuracy,
            'mismatches': [(bit_index, orig_bit, recov_bit), ...],
            'original_bits_len': originalwatermark,
            'recovered_bits_len': recoveredwatermark
        }
    """
    if not original or not recovered:
        return {
            'total_bits': 0, 'matched_bits': 0, 'mismatched_bits': 0,
            'ber': 0.0, 'accuracy': 0.0, 'mismatches': [],
            'original_bits_len': 0, 'recovered_bits_len': 0
        }

    # 
    original_bits = ''.join(f'{byte:08b}' for byte in original)
    recovered_bits = ''.join(f'{byte:08b}' for byte in recovered)
    
    min_len_bits = min(len(original_bits), len(recovered_bits))
    
    matched_bits = 0
    mismatches = []
    
    for i in range(min_len_bits):
        if original_bits[i] == recovered_bits[i]:
            matched_bits += 1
        else:
            mismatches.append((i, original_bits[i], recovered_bits[i]))
            
    total_bits = min_len_bits
    mismatched_bits = total_bits - matched_bits
    accuracy = (matched_bits / total_bits * 100) if total_bits > 0 else 0.0
    ber = (mismatched_bits / total_bits * 100) if total_bits > 0 else 0.0

    return {
        'total_bits': total_bits,
        'matched_bits': matched_bits,
        'mismatched_bits': mismatched_bits,
        'ber': ber,
        'accuracy': accuracy,
        'mismatches': mismatches,
        'original_bits_len': len(original_bits),
        'recovered_bits_len': len(recovered_bits)
    }


# ==========================================
# voting：groupwatermarkfix
# ==========================================

def vote_watermark_by_group(watermark_records: List[Dict]) -> Dict:
    """
    Function: groupvoting，recoveredoriginalwatermark
    
    Method:
        1. watermark group_idx（group）
        2. groupvoting
        3. voting（）watermark
        4. votingconsistent
        
    Inputs:
        watermark_records: watermark，：
            - point_idx: point index
            - group_idx: group
            - watermark_value: extractedwatermark
            
    Outputs:
        dict: {
            'group_votes': {group_idx: {'votes': {...}, 'winner': int, 'confidence': float}},
            'corrected_sequence': [int, ...],  #  group_idx watermark
            'correction_count': int,           # voting
            'total_groups': int,               # group
            'inconsistency_count': int         # votingconsistentgroup
        }
    """
    if not watermark_records:
        return {
            'group_votes': {},
            'corrected_sequence': [],
            'correction_count': 0,
            'total_groups': 0,
            'inconsistency_count': 0
        }
    
    # 1： group_idx 
    groups = {}
    for record in watermark_records:
        if record is None or 'group_idx' not in record:
            continue
            
        group_idx = record['group_idx']
        watermark_val = record.get('watermark_value')
        point_idx = record.get('point_idx')
        
        if group_idx not in groups:
            groups[group_idx] = {
                'values': [],
                'points': [],
                'records': []
            }
        
        groups[group_idx]['values'].append(watermark_val)
        groups[group_idx]['points'].append(point_idx)
        groups[group_idx]['records'].append(record)
    
    # 2：groupvoting
    group_votes = {}
    correction_count = 0
    inconsistency_count = 0
    
    for group_idx in sorted(groups.keys()):
        group_data = groups[group_idx]
        values = group_data['values']
        
        # statistics
        vote_counts = {}
        for val in values:
            vote_counts[val] = vote_counts.get(val, 0) + 1
        
        # voting
        winner = max(vote_counts.items(), key=lambda x: (x[1], x[0]))[0]
        max_votes = max(vote_counts.values())
        total_votes = len(values)
        confidence = max_votes / total_votes
        
        # consistent
        has_inconsistency = len(vote_counts) > 1
        if has_inconsistency:
            inconsistency_count += 1
        
        group_votes[group_idx] = {
            'votes': vote_counts,
            'winner': winner,
            'confidence': confidence,
            'total_points': total_votes,
            'inconsistent': has_inconsistency
        }
        
        # statistics, voting
        for val in values:
            if val != winner:
                correction_count += 1
    
    # 3：watermark, group_idx 
    corrected_sequence = []
    for group_idx in sorted(group_votes.keys()):
        corrected_sequence.append(group_votes[group_idx]['winner'])
    
    return {
        'group_votes': group_votes,
        'corrected_sequence': corrected_sequence,
        'correction_count': correction_count,
        'total_groups': len(groups),
        'inconsistency_count': inconsistency_count
    }


def print_voting_results(voting_results: Dict, title: str = "Hash-group voting results"):
    """
    Function: voting
    """
    print("\n" + "=" * 80)
    print(f"【{title}】")
    print("=" * 80)
    
    group_votes = voting_results.get('group_votes', {})
    correction_count = voting_results.get('correction_count', 0)
    total_groups = voting_results.get('total_groups', 0)
    inconsistency_count = voting_results.get('inconsistency_count', 0)
    
    print(f"\n📊 Voting summary:")
    print(f"  ✓ group: {total_groups}")
    print(f"  ⚠️  votingconsistentgroup: {inconsistency_count}")
    print(f"  ✏️  voting: {correction_count}")
    
    if inconsistency_count > 0:
        print(f"\nInconsistency details (first 10 shown):")
        inconsistent_groups = [
            (gid, gv) for gid, gv in sorted(group_votes.items())
            if gv.get('inconsistent', False)
        ]
        
        for gid, gv in inconsistent_groups[:10]:
            print(f"\n  🔹 group {gid}")
            print(f"     voting: {gv['votes']}")
            print(f"     : {gv['winner']}")
            print(f"     : {gv['confidence']*100:.1f}%")
            print(f"     : {gv['total_points']}")
    else:
        print(f"\n✅ groupvotingconsistent，！")
    
    print("\n" + "=" * 80)


# ==========================================
# visualization, added
# ==========================================

def visualize_watermark_mismatch(A: Tuple[float, float],
                                B: Tuple[float, float],
                                C: Tuple[float, float],
                                D_original: Tuple[float, float],
                                D_embedded: Tuple[float, float],
                                D_extracted: Tuple[float, float],
                                D_recovered: Tuple[float, float],
                                watermark_embedded: int,
                                watermark_extracted: int,
                                params,
                                shp_file: str = "",
                                geom_id: int = -1,
                                point_idx: int = -1,
                                osm_id: str = ""):
    """
    Function: visualizationwatermarkextractedError
    
    【】：
        1. originalcoordinate
        2. watermark（embedded）
        3. extractedcoordinate
        4. recoveredcoordinate
    
    Inputs:
        A, B, C: 
        D_original: originalcoordinate
        D_embedded: embeddedcoordinate（）
        D_extracted: extractedcoordinate（D_embedded）
        D_recovered: recoveredcoordinate
        watermark_embedded: embeddedwatermark
        watermark_extracted: extractedwatermark
        params: 
        shp_file: ShapeFile
        geom_id: geometryID
        point_idx: point index
        osm_id: OSM ID（）
    """
    from utils.geom_utils import (
        compute_polar_coords, get_cell_big_index, get_cell_big_center,
        get_cell_small_index, get_cell_small_center, rho_to_s, s_to_rho
    )
    
    print("\n" + "=" * 80)
    print(f"🔍 watermarkextractedErrorvisualization")
    print("=" * 80)
    print(f": {shp_file}")
    print(f"geometryID: {geom_id}")
    print(f"point index: {point_idx}")
    if osm_id:
        print(f"OSM ID: {osm_id}")
    print(f"embeddedwatermark: {watermark_embedded}")
    print(f"extractedwatermark: {watermark_extracted} ❌ mismatched")
    print("=" * 80)
    
    # ===== 1. original =====
    phi_orig, rho_orig = compute_polar_coords(A, B, C, D_original, params)
    if phi_orig is None:
        print("[Error] originalcoordinate")
        return
    
    i_big_orig, j_big_orig = get_cell_big_index(phi_orig, rho_orig, params)
    phi_big_center_orig, rho_big_center_orig = get_cell_big_center(i_big_orig, j_big_orig, params)
    i_small_orig, j_small_orig = get_cell_small_index(
        phi_orig, rho_orig, phi_big_center_orig, rho_big_center_orig, params
    )
    
    # ===== 2. embedded =====
    phi_emb, rho_emb = compute_polar_coords(A, B, C, D_embedded, params)
    if phi_emb is None:
        print("[Error] embeddedcoordinate")
        return
    
    i_big_emb, j_big_emb = get_cell_big_index(phi_emb, rho_emb, params)
    phi_big_center_emb, rho_big_center_emb = get_cell_big_center(i_big_emb, j_big_emb, params)
    
    # embeddedwatermark
    i_small_target = watermark_embedded % params.n_phi
    j_small_target = watermark_embedded // params.n_phi
    
    i_small_emb, j_small_emb = get_cell_small_index(
        phi_emb, rho_emb, phi_big_center_emb, rho_big_center_emb, params
    )
    
    # ===== 3. extracted =====
    phi_ext, rho_ext = compute_polar_coords(A, B, C, D_extracted, params)
    if phi_ext is None:
        print("[Error] extractedcoordinate")
        return
    
    i_big_ext, j_big_ext = get_cell_big_index(phi_ext, rho_ext, params)
    phi_big_center_ext, rho_big_center_ext = get_cell_big_center(i_big_ext, j_big_ext, params)
    i_small_ext, j_small_ext = get_cell_small_index(
        phi_ext, rho_ext, phi_big_center_ext, rho_big_center_ext, params
    )
    
    # ===== 4. recovered =====
    phi_rec, rho_rec = compute_polar_coords(A, B, C, D_recovered, params)
    if phi_rec is None:
        print("[Error] recoveredcoordinate")
        return
    
    i_big_rec, j_big_rec = get_cell_big_index(phi_rec, rho_rec, params)
    phi_big_center_rec, rho_big_center_rec = get_cell_big_center(i_big_rec, j_big_rec, params)
    i_small_rec, j_small_rec = get_cell_small_index(
        phi_rec, rho_rec, phi_big_center_rec, rho_big_center_rec, params
    )
    
    # ===== consistent =====
    print("\nLarge-cell consistency check")
    print(f"  original: ({i_big_orig}, {j_big_orig})")
    print(f"  embedded: ({i_big_emb}, {j_big_emb})", end="")
    if (i_big_emb, j_big_emb) == (i_big_orig, j_big_orig):
        print(" ✓ consistent")
    else:
        print(" ❌ consistent！")
    
    print(f"  extracted: ({i_big_ext}, {j_big_ext})", end="")
    if (i_big_ext, j_big_ext) == (i_big_orig, j_big_orig):
        print(" ✓ consistent")
    else:
        print(" ❌ consistent！")
    
    print(f"  recovered: ({i_big_rec}, {j_big_rec})", end="")
    if (i_big_rec, j_big_rec) == (i_big_orig, j_big_orig):
        print(" ✓ consistent")
    else:
        print(" ❌ consistent！")
    
    print("\nSmall-cell details")
    print(f"  original: ({i_small_orig}, {j_small_orig})")
    print(f"  (watermark{watermark_embedded}): ({i_small_target}, {j_small_target})")
    print(f"  embedded: ({i_small_emb}, {j_small_emb})", end="")
    if (i_small_emb, j_small_emb) == (i_small_target, j_small_target):
        print(" ✓ ")
    else:
        print(" ❌ ！")
    
    print(f"  extracted: ({i_small_ext}, {j_small_ext})")
    print(f"  recovered: ({i_small_rec}, {j_small_rec})")
    
    # ===== visualization =====
    _draw_comparison_visualization(
        A, B, C,
        D_original, D_embedded, D_extracted, D_recovered,
        i_big_orig, j_big_orig,
        i_small_orig, j_small_orig,
        i_small_target, j_small_target,
        i_small_ext, j_small_ext,
        i_small_rec, j_small_rec,
        params,
        shp_file, geom_id, point_idx
    )
    
    print("\n" + "=" * 80)


def _draw_comparison_visualization(A, B, C,
                                   D_original, D_embedded, D_extracted, D_recovered,
                                   i_big, j_big,
                                   i_small_orig, j_small_orig,
                                   i_small_target, j_small_target,
                                   i_small_ext, j_small_ext,
                                   i_small_rec, j_small_rec,
                                   params,
                                   shp_file, geom_id, point_idx):
    """
    Function: visualization
    """
    from utils.geom_utils import get_cell_big_center, rho_to_s, s_to_rho
    
    # 
    save_dir = os.path.join(os.getcwd(), "debug_output", "eval_errors")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 
    phi_big_center, rho_big_center = get_cell_big_center(i_big, j_big, params)
    
    # 
    phi_big_min = phi_big_center - params.delta_phi_big / 2
    phi_big_max = phi_big_center + params.delta_phi_big / 2
    s_big_center_val = rho_to_s(rho_big_center, params)
    s_big_min = s_big_center_val - params.delta_s_big / 2
    s_big_max = s_big_center_val + params.delta_s_big / 2
    
    # ：coordinatecoordinate
    BA_vec = np.array(A) - np.array(B)
    BC_vec = np.array(C) - np.array(B)
    L_ref = np.linalg.norm(BC_vec)
    
    def polar_to_cart(phi, rho):
        phi_BA = math.atan2(BA_vec[1], BA_vec[0])
        phi_abs = phi_BA + phi
        dist = rho * L_ref
        x = B[0] + dist * math.cos(phi_abs)
        y = B[1] + dist * math.sin(phi_abs)
        return x, y
    
    # 
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.set_title(f'watermarkextractedError\n: {os.path.basename(shp_file)}, geometryID: {geom_id}, point index: {point_idx}',
                fontweight='bold', fontsize=14)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    
    # =====  =====
    ax.plot(*A, 'go', markersize=8, label='A ()', zorder=5)
    ax.plot(*B, 'mo', markersize=8, label='B ()', zorder=5)
    ax.plot(*C, 'co', markersize=8, label='C ()', zorder=5)
    
    # =====  =====
    i_range = range(max(0, i_big - 1), min(params.num_phi_cells, i_big + 2))
    j_range = range(max(0, j_big - 1), min(params.num_rho_cells, j_big + 2))
    
    for i in i_range:
        phi_line = i * params.delta_phi_big - math.pi
        rho_samples = np.linspace(params.rho_min, params.rho_max, 50)
        x_v = [polar_to_cart(phi_line, r)[0] for r in rho_samples]
        y_v = [polar_to_cart(phi_line, r)[1] for r in rho_samples]
        ax.plot(x_v, y_v, 'k--', alpha=0.3, linewidth=1.0, zorder=1)
    
    for j in j_range:
        s_line = params.s_min + j * params.delta_s_big
        rho_line = s_to_rho(s_line, params)
        phi_start = (i_big - 1) * params.delta_phi_big - math.pi
        phi_end = (i_big + 2) * params.delta_phi_big - math.pi
        phi_samples = np.linspace(phi_start, phi_end, 50)
        x_v = [polar_to_cart(p, rho_line)[0] for p in phi_samples]
        y_v = [polar_to_cart(p, rho_line)[1] for p in phi_samples]
        ax.plot(x_v, y_v, 'k--', alpha=0.3, linewidth=1.0, zorder=1)
    
    # =====  =====
    for i in range(params.n_phi + 1):
        phi_line = phi_big_min + i * params.delta_phi_small
        s_vals = np.linspace(s_big_min, s_big_max, 20)
        rho_vals = [s_to_rho(s, params) for s in s_vals]
        x_v = [polar_to_cart(phi_line, r)[0] for r in rho_vals]
        y_v = [polar_to_cart(phi_line, r)[1] for r in rho_vals]
        ax.plot(x_v, y_v, 'b-', alpha=0.2, linewidth=0.8, zorder=1)
    
    for j in range(params.n_rho + 1):
        s_line = s_big_min + j * params.delta_s_small
        rho_line = s_to_rho(s_line, params)
        phi_vals = np.linspace(phi_big_min, phi_big_max, 20)
        x_v = [polar_to_cart(p, rho_line)[0] for p in phi_vals]
        y_v = [polar_to_cart(p, rho_line)[1] for p in phi_vals]
        ax.plot(x_v, y_v, 'b-', alpha=0.2, linewidth=0.8, zorder=1)
    
    # ===== 4, 20%=====
    def fill_cell(i, j, color, label):
        p_min = phi_big_min + i * params.delta_phi_small
        p_max = p_min + params.delta_phi_small
        s_min_loc = s_big_min + j * params.delta_s_small
        s_max_loc = s_min_loc + params.delta_s_small
        
        pts = []
        for p in np.linspace(p_min, p_max, 5): 
            pts.append(polar_to_cart(p, s_to_rho(s_min_loc, params)))
        for s in np.linspace(s_min_loc, s_max_loc, 5): 
            pts.append(polar_to_cart(p_max, s_to_rho(s, params)))
        for p in np.linspace(p_max, p_min, 5): 
            pts.append(polar_to_cart(p, s_to_rho(s_max_loc, params)))
        for s in np.linspace(s_max_loc, s_min_loc, 5): 
            pts.append(polar_to_cart(p_min, s_to_rho(s, params)))
        
        poly = MplPolygon(pts, facecolor=color, alpha=0.2, label=label, edgecolor=None, zorder=2)
        ax.add_patch(poly)
    
    # 
    fill_cell(i_small_orig, j_small_orig, 'red', f'1.original ({i_small_orig},{j_small_orig})')
    fill_cell(i_small_target, j_small_target, 'blue', f'2. ({i_small_target},{j_small_target})')
    fill_cell(i_small_ext, j_small_ext, 'orange', f'3.extracted ({i_small_ext},{j_small_ext})')
    fill_cell(i_small_rec, j_small_rec, 'purple', f'4.recovered ({i_small_rec},{j_small_rec})')
    
    # ===== 4coordinate =====
    ax.plot(*D_original, 'r^', markersize=12, label='Doriginal', zorder=7)
    ax.plot(*D_embedded, 'bs', markersize=12, label='Dembedded()', zorder=7)
    ax.plot(*D_extracted, 'o', color='orange', markersize=12, label='Dextracted()', zorder=7)
    ax.plot(*D_recovered, 'p', color='purple', markersize=12, label='Drecovered', zorder=7)
    
    # 
    offset = L_ref * 0.02  # 
    ax.text(D_original[0] + offset, D_original[1] + offset, 'original', fontsize=10, color='red')
    ax.text(D_embedded[0] + offset, D_embedded[1] + offset, 'embedded', fontsize=10, color='blue')
    ax.text(D_extracted[0] + offset, D_extracted[1] + offset, 'extracted', fontsize=10, color='orange')
    ax.text(D_recovered[0] + offset, D_recovered[1] + offset, 'recovered', fontsize=10, color='purple')
    
    # ===== Zoom =====
    all_x = [D_original[0], D_embedded[0], D_extracted[0], D_recovered[0]]
    all_y = [D_original[1], D_embedded[1], D_extracted[1], D_recovered[1]]
    
    # 
    rho_corners = [s_to_rho(s_big_min, params), s_to_rho(s_big_max, params)]
    phi_corners = [phi_big_min, phi_big_max]
    for p in phi_corners:
        for r in rho_corners:
            zx, zy = polar_to_cart(p, r)
            all_x.append(zx)
            all_y.append(zy)
    
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    center_x, center_y = (min_x + max_x)/2, (min_y + max_y)/2
    span_x, span_y = max_x - min_x, max_y - min_y
    zoom_span = max(span_x, span_y) * 1.8
    if zoom_span == 0: zoom_span = L_ref * 0.1
    
    ax.set_xlim(center_x - zoom_span/2, center_x + zoom_span/2)
    ax.set_ylim(center_y - zoom_span/2, center_y + zoom_span/2)
    
    # 
    ax.legend(loc='upper right', fontsize=10)
    
    # 
    filename = f"error_geom{geom_id:04d}_point{point_idx:04d}.png"
    save_path = os.path.join(save_dir, filename)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"\n✓ visualization: {save_path}")


# ==========================================
# watermark
# ==========================================

def parse_watermark_record(line: str) -> Optional[Dict]:
    """
    Function: watermark
    
    Format:point_idx|part_idx|original_x,original_y|embedded_x,embedded_y|watermark_value
    
    Outputs:
        dict: {
            'point_idx': int,
            'part_idx': int,
            'original_coord': (x, y),
            'embedded_coord': (x, y),
            'watermark_value': int
        }
    """
    try:
        parts = line.strip().split('|')
        
        # 【fix 1】， >= 5 
        if len(parts) < 5:
            return None
        
        point_idx = int(parts[0])
        part_idx = int(parts[1])
        
        orig_parts = parts[2].split(',')
        original_coord = (float(orig_parts[0]), float(orig_parts[1]))
        
        emb_parts = parts[3].split(',')
        embedded_coord = (float(emb_parts[0]), float(emb_parts[1]))
        
        watermark_value = int(parts[4])
        
        # 
        record = {
            'point_idx': point_idx,
            'part_idx': part_idx,
            'original_coord': original_coord,
            'embedded_coord': embedded_coord,
            'watermark_value': watermark_value
        }
        
        # 【fix 2】added , 6: group_idx, 7: i_big,j_big
        if len(parts) >= 6:
            record['group_idx'] = int(parts[5])
            
        if len(parts) >= 7:
            try:
                i_big, j_big = map(int, parts[6].split(','))
                record['i_big'] = i_big
                record['j_big'] = j_big
            except ValueError:
                pass
                
        return record
    except Exception as e:
        print(f"Error: {e}") 
        return None

def compare_watermark_by_point(embedded_records: List[Dict],
                              extracted_records: List[Dict],
                              geom_coords: List[List[Tuple]] = None,
                              params = None,
                              shp_file: str = "",
                              geom_id: int = -1,
                              osm_id: str = "") -> Dict:
    """
    Function: point indexembeddedextractedwatermark（，visualization）
    
    Additional features:
        - consistent
        - watermarkmismatchedvisualization
        - point indexWarning
    
    Inputs:
        embedded_records: embeddedwatermark
        extracted_records: extractedwatermark
        geom_coords: geometrycoordinate（Error）
        params: （visualization）
        shp_file: ShapeFile
        geom_id: geometryID
        osm_id: OSM ID
        
    Outputs:
        dict: statistics
    """
    # point index
    embedded_dict = {}
    for rec in embedded_records:
        key = (rec['point_idx'], rec['part_idx'])
        embedded_dict[key] = rec
    
    extracted_dict = {}
    for rec in extracted_records:
        key = (rec['point_idx'], rec['part_idx'])
        extracted_dict[key] = rec
    
    # point index
    all_keys = set(embedded_dict.keys()) | set(extracted_dict.keys())
    
    if not all_keys:
        return {
            'total_points': 0,
            'matched_points': 0,
            'mismatched_points': 0,
            'accuracy': 0.0,
            'mismatches': [],
            'embedding_stats': {},
            'recovery_stats': {}
        }
    
    matched = 0
    mismatches = []
    embedding_offsets = []
    recovery_errors = []
    big_cell_mismatches = 0  # consistent
    
    for key in sorted(all_keys):
        emb_rec = embedded_dict.get(key)
        ext_rec = extracted_dict.get(key)
        
        # ===== point index =====
        if emb_rec is None or ext_rec is None:
            print(f"\n⚠️  point index:")
            print(f"    : {shp_file}")
            if osm_id:
                print(f"    OSM ID: {osm_id}")
            print(f"    geometryID: {geom_id}")
            print(f"    point index: {key[0]}, group: {key[1]}")
            if emb_rec is None:
                print(f"    : embedded")
            else:
                print(f"    : extracted")
            
            mismatches.append({
                'point_idx': key[0],
                'part_idx': key[1],
                'reason': 'missing' if ext_rec is None else 'extra',
                'embedded': emb_rec,
                'extracted': ext_rec
            })
            continue
        
        # ===== watermarkmatched =====
        if emb_rec['watermark_value'] == ext_rec['watermark_value']:
            matched += 1
        else:
            # watermarkmismatched，visualization
            print(f"\n❌ watermarkmismatched:")
            print(f"    : {shp_file}")
            if osm_id:
                print(f"    OSM ID: {osm_id}")
            print(f"    geometryID: {geom_id}")
            print(f"    point index: {key[0]}, group: {key[1]}")
            print(f"    embeddedwatermark: {emb_rec['watermark_value']}")
            print(f"    extractedwatermark: {ext_rec['watermark_value']}")
            
            mismatches.append({
                'point_idx': key[0],
                'part_idx': key[1],
                'reason': 'value_mismatch',
                'embedded_value': emb_rec['watermark_value'],
                'extracted_value': ext_rec['watermark_value'],
                'embedded': emb_rec,
                'extracted': ext_rec
            })
            
            # ===== consistentvisualization =====
            if params is not None and geom_coords is not None:
                point_idx = key[0]
                part_idx = key[1]
                
                # coordinate
                if part_idx < len(geom_coords) and point_idx >= 3:
                    part_coords = geom_coords[part_idx]
                    if point_idx < len(part_coords):
                        # A, B, C, Dcoordinate
                        # ：embeddedcoordinate, extractedconsistent
                        A_coord = emb_rec['embedded_coord'] if point_idx >= 3 else part_coords[point_idx - 3]
                        B_coord = emb_rec['embedded_coord'] if point_idx >= 2 else part_coords[point_idx - 2]
                        C_coord = emb_rec['embedded_coord'] if point_idx >= 1 else part_coords[point_idx - 1]
                        
                        # ，embeddedcoordinate
                        # ：originalgeometrycoordinate3 + 
                        if point_idx >= 3 and len(part_coords) > point_idx:
                            # , embeddedcoordinate
                            # embeddedcoordinate，
                            # embeddedShapeFile
                            
                            # ，visualization
                            # 
                            pass
        
        # embedded
        offset_x = emb_rec['embedded_coord'][0] - emb_rec['original_coord'][0]
        offset_y = emb_rec['embedded_coord'][1] - emb_rec['original_coord'][1]
        offset_dist = math.sqrt(offset_x**2 + offset_y**2)
        embedding_offsets.append({
            'point_idx': key[0],
            'offset_x': offset_x,
            'offset_y': offset_y,
            'offset_dist': offset_dist
        })
        
        # recoverederror
        recovery_error_x = ext_rec['original_coord'][0] - emb_rec['original_coord'][0]
        recovery_error_y = ext_rec['original_coord'][1] - emb_rec['original_coord'][1]
        recovery_error_dist = math.sqrt(recovery_error_x**2 + recovery_error_y**2)
        recovery_errors.append({
            'point_idx': key[0],
            'error_x': recovery_error_x,
            'error_y': recovery_error_y,
            'error_dist': recovery_error_dist
        })
    
    # statistics
    total_points = len(all_keys)
    mismatched_points = total_points - matched
    accuracy = matched / total_points if total_points > 0 else 0.0
    
    # embeddedstatistics
    if embedding_offsets:
        offsets_array = np.array([o['offset_dist'] for o in embedding_offsets])
        embedding_stats = {
            'max_offset': float(np.max(offsets_array)),
            'min_offset': float(np.min(offsets_array)),
            'mean_offset': float(np.mean(offsets_array)),
            'std_offset': float(np.std(offsets_array))
        }
    else:
        embedding_stats = {}
    
    # recoverederrorstatistics
    if recovery_errors:
        errors_array = np.array([e['error_dist'] for e in recovery_errors])
        recovery_stats = {
            'max_error': float(np.max(errors_array)),
            'min_error': float(np.min(errors_array[errors_array > 1e-10])) if np.any(errors_array > 1e-10) else 0.0,
            'mean_error': float(np.mean(errors_array)),
            'std_error': float(np.std(errors_array))
        }
    else:
        recovery_stats = {}
    
    return {
        'total_points': total_points,
        'matched_points': matched,
        'mismatched_points': mismatched_points,
        'accuracy': accuracy,
        'mismatches': mismatches,
        'embedding_stats': embedding_stats,
        'recovery_stats': recovery_stats,
        'embedding_offsets': embedding_offsets,
        'recovery_errors': recovery_errors,
        'big_cell_mismatches': big_cell_mismatches
    }


def read_watermark_file(file_path: str) -> List[Dict]:
    """
    Function: TXTwatermark
    
    Supported formats:
        : point_idx|part_idx|original_x,original_y|embedded_x,embedded_y|watermark_value
        : （extractedwatermark，coordinate）
    
    Outputs:
        List[Dict]: watermark，point index、、coordinatewatermark
    """
    if not os.path.exists(file_path):
        return []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 
        lines = [line.strip() for line in content.split('\n') 
                if line.strip() and not line.startswith('#')]
        
        if not lines:
            return []
        
        # ：'|'，
        is_new_format = '|' in lines[0]
        
        if is_new_format:
            # ：
            records = []
            for line in lines:
                record = parse_watermark_record(line)
                if record:
                    records.append(record)
            return records
        else:
            # ：，coordinate
            # ，
            return []
        
    except Exception as e:
        print(f"  [Error] Failed to read watermark file: {file_path}\n         {e}")
        return []


def compare_watermark_files(embedded_path: str,
                           extracted_path: str,
                           shp_path: str = "",
                           params = None,
                           geom_id: int = -1,
                           osm_id: str = "") -> Optional[Dict]:
    """
    Function: watermark（，voting）
    
    Inputs:
        embedded_path: embeddedwatermark
        extracted_path: extractedwatermark
        shp_path: ShapeFile
        params: 
        geom_id: geometryID
        osm_id: OSM ID
        
    Outputs:
        Dict: statistics，：
            - statistics
            - embedded_records: embeddedwatermark（voting）
            - extracted_records: extractedwatermark（voting）
            None
    """
    # 
    embedded_records = read_watermark_file(embedded_path)
    extracted_records = read_watermark_file(extracted_path)
    
    # ，None
    if not embedded_records and not extracted_records:
        return None
    
    # , ，visualization
    stats = compare_watermark_by_point(
        embedded_records, extracted_records,
        geom_coords=None,  # geometrycoordinate，
        params=params,
        shp_file=shp_path,
        geom_id=geom_id,
        osm_id=osm_id
    )
    
    # 【added】watermarkvoting
    if stats is not None:
        stats['embedded_records'] = embedded_records
        stats['extracted_records'] = extracted_records
    
    return stats


# ==========================================
# coordinate
# ==========================================

def calculate_coordinate_errors(coords1: List[Tuple[float, float]],
                               coords2: List[Tuple[float, float]]) -> Dict:
    """
    Function: coordinateerror
    【fix】： errors.tolist() ， errors  list
    """
    if len(coords1) != len(coords2):
        print(f"  [Warning] coordinateconsistent: {len(coords1)} vs {len(coords2)}")
        min_len = min(len(coords1), len(coords2))
        coords1 = coords1[:min_len]
        coords2 = coords2[:min_len]
    
    errors = []
    for (x1, y1), (x2, y2) in zip(coords1, coords2):
        error = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        errors.append(error)
    
    if not errors:
        return {
            "total_points": 0,
            "max_error": 0.0,
            "min_error": 0.0,
            "mean_error": 0.0,
            "median_error": 0.0,
            "rmse": 0.0,
            "std_error": 0.0,
            "errors": []
        }
    
    errors_array = np.array(errors)
    
    return {
        "total_points": len(errors),
        "max_error": float(np.max(errors_array)),
        "min_error": float(np.min(errors_array[errors_array > 0])) if np.any(errors_array > 0) else 0.0,
        "mean_error": float(np.mean(errors_array)),
        "median_error": float(np.median(errors_array)),
        "rmse": float(np.sqrt(np.mean(errors_array ** 2))),
        "std_error": float(np.std(errors_array)),
        "errors": errors  # 【fix】 list， .tolist
    }


def compare_geometry_coords(geom1, geom2) -> Dict:
    """
    Function: Shapelygeometrycoordinate
    
    Inputs:
        geom1: Shapelygeometry
        geom2: Shapelygeometry
        
    Outputs:
        dict: statistics（errorstatistics）
    """
    from utils.shp_utils import get_coords_from_geom
    
    # extractedcoordinate
    coords_list1 = get_coords_from_geom(geom1)
    coords_list2 = get_coords_from_geom(geom2)
    
    if len(coords_list1) != len(coords_list2):
        print(f"  [Warning] geometryconsistent: {len(coords_list1)} vs {len(coords_list2)}")
    
    # 
    all_errors = []
    part_stats = []
    
    for i, (part1, part2) in enumerate(zip(coords_list1, coords_list2)):
        part_stat = calculate_coordinate_errors(part1, part2)
        part_stats.append(part_stat)
        all_errors.extend(part_stat["errors"])
    
    # statistics
    if all_errors:
        errors_array = np.array(all_errors)
        overall_stats = {
            "num_parts": len(coords_list1),
            "total_points": len(all_errors),
            "max_error": float(np.max(errors_array)),
            "min_error": float(np.min(errors_array[errors_array > 0])) if np.any(errors_array > 0) else 0.0,
            "mean_error": float(np.mean(errors_array)),
            "median_error": float(np.median(errors_array)),
            "rmse": float(np.sqrt(np.mean(errors_array ** 2))),
            "std_error": float(np.std(errors_array)),
            "part_stats": part_stats
        }
    else:
        overall_stats = {
            "num_parts": 0,
            "total_points": 0,
            "max_error": 0.0,
            "min_error": 0.0,
            "mean_error": 0.0,
            "median_error": 0.0,
            "rmse": 0.0,
            "std_error": 0.0,
            "part_stats": []
        }
    
    return overall_stats


# ==========================================
# statistics
# ==========================================

def aggregate_watermark_stats(stats_list: List[Dict]) -> Dict:
    """Function: watermarkstatistics"""
    if not stats_list:
        return {
            "num_geometries": 0,
            "total_points": 0,
            "total_geom_vertices": 0,       # added
            "total_embedded_points": 0,     # added
            "total_embedded_bits": 0,       # added
            "embedding_rate": 0.0,          # added
            "avg_bits_per_point": 0.0,      # added
            "matched_points": 0,
            "mismatched_points": 0,
            "overall_accuracy": 0.0,
            "embedding_offset_stats": {},
            "recovery_error_stats": {}
        }
    
    #  total_points “embedded”
    total_embedded_points = sum(s.get("total_points", 0) for s in stats_list)
    matched_points = sum(s.get("matched_points", 0) for s in stats_list)
    mismatched_points = sum(s.get("mismatched_points", 0) for s in stats_list)
    
    overall_accuracy = matched_points / total_embedded_points if total_embedded_points > 0 else 0.0
    
    # 【added】
    total_geom_vertices = sum(s.get("geom_total_vertices", 0) for s in stats_list)
    total_embedded_bits = total_embedded_points * 8  # watermark, 0-2558, bits
    
    embedding_rate = total_embedded_points / total_geom_vertices if total_geom_vertices > 0 else 0.0
    avg_bits_per_point = total_embedded_bits / total_geom_vertices if total_geom_vertices > 0 else 0.0
    
    # embeddedstatistics
    all_offsets = []
    for stat in stats_list:
        if 'embedding_offsets' in stat:
            all_offsets.extend([o['offset_dist'] for o in stat['embedding_offsets']])
    
    if all_offsets:
        offsets_array = np.array(all_offsets)
        embedding_offset_stats = {
            'total_offsets': len(all_offsets),
            'max_offset': float(np.max(offsets_array)),
            'min_offset': float(np.min(offsets_array)),
            'mean_offset': float(np.mean(offsets_array)),
            'std_offset': float(np.std(offsets_array))
        }
    else:
        embedding_offset_stats = {}
    
    # recoverederrorstatistics
    all_errors = []
    for stat in stats_list:
        if 'recovery_errors' in stat:
            all_errors.extend([e['error_dist'] for e in stat['recovery_errors']])
    
    if all_errors:
        errors_array = np.array(all_errors)
        recovery_error_stats = {
            'total_errors': len(all_errors),
            'max_error': float(np.max(errors_array)),
            'min_error': float(np.min(errors_array)),
            'mean_error': float(np.mean(errors_array)),
            'std_error': float(np.std(errors_array))
        }
    else:
        recovery_error_stats = {}
    
    return {
        "num_geometries": len(stats_list),
        "total_points": total_embedded_points, # 
        "total_geom_vertices": total_geom_vertices,
        "total_embedded_points": total_embedded_points,
        "total_embedded_bits": total_embedded_bits,
        "embedding_rate": embedding_rate,
        "avg_bits_per_point": avg_bits_per_point,
        "matched_points": matched_points,
        "mismatched_points": mismatched_points,
        "overall_accuracy": overall_accuracy,
        "embedding_offset_stats": embedding_offset_stats,
        "recovery_error_stats": recovery_error_stats
    }


def aggregate_geometry_stats(stats_list: List[Dict]) -> Dict:
    """Function: geometrystatistics"""
    if not stats_list:
        return {
            "num_geometries": 0,
            "total_points": 0,
            "max_error": 0.0,
            "min_error": 0.0,
            "mean_error": 0.0,
            "median_error": 0.0,
            "rmse": 0.0
        }
    
    all_errors = []
    for stat in stats_list:
        if "errors" in stat:
            all_errors.extend(stat["errors"])
        elif "part_stats" in stat:
            for part in stat["part_stats"]:
                all_errors.extend(part["errors"])
    
    if all_errors:
        errors_array = np.array(all_errors)
        return {
            "num_geometries": len(stats_list),
            "total_points": len(all_errors),
            "max_error": float(np.max(errors_array)),
            "min_error": float(np.min(errors_array[errors_array > 0])) if np.any(errors_array > 0) else 0.0,
            "mean_error": float(np.mean(errors_array)),
            "median_error": float(np.median(errors_array)),
            "rmse": float(np.sqrt(np.mean(errors_array ** 2))),
            "std_error": float(np.std(errors_array))
        }
    else:
        return {
            "num_geometries": 0,
            "total_points": 0,
            "max_error": 0.0,
            "min_error": 0.0,
            "mean_error": 0.0,
            "median_error": 0.0,
            "rmse": 0.0,
            "std_error": 0.0
        }


# ==========================================
# 
# ==========================================
def format_watermark_stats(stats: Dict, title: str = "watermarkstatistics") -> str:
    """Function: watermarkstatistics（）"""
    lines = []
    lines.append(f"\n{'=' * 70}")
    lines.append(title)
    lines.append('=' * 70)
    lines.append(f"  geometry: {stats.get('num_geometries', 0)}")
    
    # 【added】
    lines.append(f"\nCapacity Analysis")
    lines.append(f"  maptotal points(): {stats.get('total_geom_vertices', 0)}")
    lines.append(f"  embedded: {stats.get('total_embedded_points', stats.get('total_points', 0))}")
    lines.append(f"  embeddedwatermarkbit: {stats.get('total_embedded_bits', 0)} bits")
    lines.append(f"  embedded: {stats.get('embedding_rate', 0.0) * 100:.2f}%")
    lines.append(f"  embeddedbit(): {stats.get('avg_bits_per_point', 0.0):.4f} bits/point")
    
    # consistent
    lines.append(f"\nConsistency Analysis")
    lines.append(f"  : {stats.get('total_points', 0)}")
    lines.append(f"  matched: {stats.get('matched_points', 0)}")
    lines.append(f"  mismatched: {stats.get('mismatched_points', 0)}")
    lines.append(f"  accuracy: {stats.get('overall_accuracy', 0.0) * 100:.4f}%")
    
    # embeddedstatistics
    emb_stats = stats.get('embedding_offset_stats', {})
    if emb_stats:
        lines.append(f"\nEmbedding Offset Statistics")
        lines.append(f"  : {emb_stats.get('max_offset', 0.0):.10e}")
        lines.append(f"  : {emb_stats.get('min_offset', 0.0):.10e}")
        lines.append(f"  : {emb_stats.get('mean_offset', 0.0):.10e}")
        lines.append(f"  standard deviation: {emb_stats.get('std_offset', 0.0):.10e}")
    
    # recoverederrorstatistics
    rec_stats = stats.get('recovery_error_stats', {})
    if rec_stats:
        lines.append(f"\nRecovery Error Statistics")
        lines.append(f"  error: {rec_stats.get('max_error', 0.0):.10e}")
        lines.append(f"  error: {rec_stats.get('min_error', 0.0):.10e}")
        lines.append(f"  error: {rec_stats.get('mean_error', 0.0):.10e}")
        lines.append(f"  errorstandard deviation: {rec_stats.get('std_error', 0.0):.10e}")
    
    lines.append('=' * 70)
    
    return '\n'.join(lines)


def format_geometry_stats(stats: Dict, title: str = "mapstatistics") -> str:
    """Function: geometrystatistics"""
    lines = []
    lines.append(f"\n{'=' * 60}")
    lines.append(title)
    lines.append('=' * 60)
    lines.append(f"  geometry: {stats.get('num_geometries', 0)}")
    lines.append(f"  total points: {stats.get('total_points', 0)}")
    lines.append(f"  error: {stats.get('max_error', 0.0):.10e}")
    lines.append(f"  error: {stats.get('min_error', 0.0):.10e}")
    lines.append(f"  error: {stats.get('mean_error', 0.0):.10e}")
    lines.append(f"  error: {stats.get('median_error', 0.0):.10e}")
    lines.append(f"  error(RMSE): {stats.get('rmse', 0.0):.10e}")
    lines.append(f"  standard deviation: {stats.get('std_error', 0.0):.10e}")
    lines.append('=' * 60)
    
    return '\n'.join(lines)

