import sys
try:
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    if sys.stderr.encoding != 'utf-8':
        sys.stderr.reconfigure(encoding='utf-8')
except:
    pass

import pandas as pd
import numpy as np
import warnings
import os
import time
import math
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

# Suppress warnings
warnings.filterwarnings('ignore')

# Constants
DEPOT_COORDS = (41.0007214468111, 29.1674596443933) # Lat, Lon
WORKING_DAYS = ['M', 'T', 'W', 'R', 'F', 'U']

def parse_service_time(val):
    try:
        if isinstance(val, (int, float)):
            return float(val) * 24 * 60 
        val = str(val)
        parts = val.split(':')
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return 0
    except:
        return 0

def load_with_engine(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.lower().strip().endswith('.xls'):
        return pd.read_excel(file_path, engine='xlrd')
    return pd.read_excel(file_path, engine='openpyxl')

def load_and_preprocess_data(file_path):
    # Same as V9
    print("DEBUG: Loading data...")
    df = load_with_engine(file_path)
    if 'TERRITORY ID' in df.columns:
        df = df[df['TERRITORY ID'] != 'KAPALI']
    if 'Şube Durumu' in df.columns:
        df = df[~df['Şube Durumu'].astype(str).str.contains('Kapalı', case=False, na=False)]
        
    df['LATITUDE'] = pd.to_numeric(df['LATITUDE'].astype(str).str.replace(',', '.'), errors='coerce')
    df['LONGITUDE'] = pd.to_numeric(df['LONGITUDE'].astype(str).str.replace(',', '.'), errors='coerce')
    df = df.dropna(subset=['LATITUDE', 'LONGITUDE', 'FREKANS', 'TERRITORY ID'])
    
    if 'SERVICE TIME' in df.columns:
        df['ParsedServiceTime'] = df['SERVICE TIME'].apply(parse_service_time)
    else:
        df['ParsedServiceTime'] = 0
    
    # Standardize Days for Partial Logic
    def clean_day(d):
        d_str = str(d).strip().upper()
        if 'PAZARTESI' in d_str or 'MONDAY' in d_str: return 'M'
        if 'SALI' in d_str or 'TUESDAY' in d_str: return 'T'
        if 'ÇARŞAMBA' in d_str or 'WEDNESDAY' in d_str: return 'W'
        if 'PERŞEMBE' in d_str or 'THURSDAY' in d_str: return 'R'
        if 'CUMA' in d_str or 'FRIDAY' in d_str: return 'F'
        if 'CUMARTESI' in d_str or 'SATURDAY' in d_str: return 'U'
        if 'PAZAR' in d_str or 'SUNDAY' in d_str: return 'S'
        
        if d_str in ['M', 'T', 'W', 'R', 'F', 'U', 'S']: return d_str
        if '1' in d_str: return 'M'
        if '2' in d_str: return 'T'
        if '3' in d_str: return 'W'
        if '4' in d_str: return 'R'
        if '5' in d_str: return 'F'
        if '6' in d_str: return 'U'
        return 'M' 
        
    if 'DAY' in df.columns:
        df['NormalizedDay'] = df['DAY'].apply(clean_day)
    else:
        df['NormalizedDay'] = 'M'

    return df

# Helper for TSP (Fast)
def solve_tsp_nearest_neighbor_fast(dist_matrix):
    N = dist_matrix.shape[0]
    visited = np.zeros(N, dtype=bool)
    curr = 0
    tour = [curr]
    visited[curr] = True
    for _ in range(N - 1):
        row = dist_matrix[curr].copy()
        row[visited] = np.inf
        nearest = np.argmin(row)
        curr = nearest
        tour.append(curr)
        visited[curr] = True
    return tour

# --- PARTIAL STRATEGY ---
# Locks X% of points. Optimizes remainder using V9 logic.

def optimize_territory(territory_id, territory_df, allowed_days=None, depot_coords=None, preservation_rate=0.95):
    if allowed_days is None: allowed_days = WORKING_DAYS
    if depot_coords is None: depot_coords = DEPOT_COORDS
    
    points = territory_df[['LATITUDE', 'LONGITUDE']].values
    frequencies = territory_df['FREKANS'].values
    service_times = territory_df['ParsedServiceTime'].values
    indices = territory_df.index.values 
    if 'NormalizedDay' not in territory_df.columns:
        def clean_day(d):
            d_str = str(d).strip().upper()
            if 'PAZARTESI' in d_str or 'MONDAY' in d_str: return 'M'
            if 'SALI' in d_str or 'TUESDAY' in d_str: return 'T'
            if 'ÇARŞAMBA' in d_str or 'WEDNESDAY' in d_str: return 'W'
            if 'PERŞEMBE' in d_str or 'THURSDAY' in d_str: return 'R'
            if 'CUMA' in d_str or 'FRIDAY' in d_str: return 'F'
            if 'CUMARTESI' in d_str or 'SATURDAY' in d_str: return 'U'
            if 'PAZAR' in d_str or 'SUNDAY' in d_str: return 'S'
            
            if d_str in ['M', 'T', 'W', 'R', 'F', 'U', 'S']: return d_str
            if '1' in d_str: return 'M'
            if '2' in d_str: return 'T'
            if '3' in d_str: return 'W'
            if '4' in d_str: return 'R'
            if '5' in d_str: return 'F'
            if '6' in d_str: return 'U'
            return 'M' 
            
        if 'DAY' in territory_df.columns:
            territory_df['NormalizedDay'] = territory_df['DAY'].apply(clean_day)
        else:
             territory_df['NormalizedDay'] = 'M'

    days = territory_df['NormalizedDay'].values
    N = len(points)
    num_bins = len(allowed_days)
    if num_bins == 0: num_bins = 1
    
    print(f"DEBUG: Processing Partial T-{territory_id}, Pres%={preservation_rate}, Size: {N}")

    # --- 1. IDENTIFY FIXED vs MOBILE POINTS ---
    # Logic: Group by Day -> Calc Centroid -> Sort by Dist -> Lock top Rate%
    
    is_fixed = np.zeros(N, dtype=bool)
    
    # Filter valid days
    valid_mask = np.isin(days, allowed_days)
    # If point has invalid day, it MUST be mobile.
    
    for d in allowed_days:
        # Indices of points currently on this day
        mask_d = (days == d)
        idxs_local = np.where(mask_d)[0]
        
        count = len(idxs_local)
        if count == 0: continue
        
        # Calculate Centroid
        subset_p = points[idxs_local]
        # Use scaled lon for better dist
        subset_p_scaled = subset_p.copy()
        subset_p_scaled[:, 1] *= 0.75
        
        centroid = np.mean(subset_p_scaled, axis=0)
        
        # Calc Dists to Centroid
        dists = cdist(subset_p_scaled, [centroid], metric='euclidean').flatten()
        
        # Sort Ascending (Closest first -> Best to Keep)
        # OR Desceding?
        # User: "Partial modelde günü değişecek o "küçük azınlığı" seçerken, o günkü kümelenmeye en uzak / en aykırı duranları hedeflemem doğru olur mu?" -> YES.
        # So we KEEP the CLOSER ones.
        
        sorted_order = np.argsort(dists) # Ascending
        
        num_to_keep = int(math.ceil(count * preservation_rate))
        # Ensure at least 1 moves if rate < 1.0? 
        if preservation_rate < 1.0 and count > 1 and num_to_keep == count:
             num_to_keep = count - 1 
             
        keep_local_indices = sorted_order[:num_to_keep]
        
        # Mark global indices as fixed
        global_indices_to_lock = idxs_local[keep_local_indices]
        is_fixed[global_indices_to_lock] = True

    # High freq points (8, 12, 16) handling logic in Partial?
    # If they are fixed, they are fixed.
    # If they are mobile, they go through standard V9 High Freq logic?
    # Simpler: If a High Freq is mobile, we treat it as High Freq in V9.
    # BUT V9 separates High Freq first.
    
    # Segregate Data
    # Fixed Data
    df_fixed = territory_df[is_fixed].copy()
    res_fixed = []
    
    # Calculate Pre-Load from Fixed Points
    bin_loads = np.zeros(num_bins)
    
    for i, row in df_fixed.iterrows():
        d = row['NormalizedDay']
        f = row['FREKANS']
        if d in allowed_days:
            d_idx = allowed_days.index(d)
            load_val = f # Simple load
            bin_loads[d_idx] += load_val
            
            res_fixed.append({
                'Index': i,
                'Cluster': d_idx,
                'Day': d,
                'Lat': row['LATITUDE'],
                'Lon': row['LONGITUDE'],
                'Freq': f,
                'ServiceTime': row['ParsedServiceTime']
            })
    
    # Mobile Data
    df_mobile = territory_df[~is_fixed].copy()
    
    # If no mobile points, we act as Week Only (just return fixed)
    if len(df_mobile) == 0:
        res_df = pd.DataFrame(res_fixed)
        # proceed to Week Logic
    else:
        # --- 2. OPTIMIZE MOBILE POINTS (V9 LOGIC) ---
        # We need to run V9 logic but inject 'bin_loads' as starting state.
        # Since V9 code is complex to copy-paste inside a function, 
        # We will write a simplified "Greedy Insertion" or "Mini-V9".
        # Creating a full recursive V9 here is risky/duplicate.
        # Given "Partial" implies small number of points (5-10%), a simple Greedy or Nearest Neighbor assignment 
        # respecting constraints is likely sufficient and safer.
        
        # Strategy for Mobile Points:
        # 1. Sort by Freq Desc
        # 2. Assign to Best Day (Spatial + Load Balance)
        
        mobile_points = df_mobile[['LATITUDE', 'LONGITUDE']].values
        mobile_freqs = df_mobile['FREKANS'].values
        mobile_indices = df_mobile.index.values
        
        mobile_results = []
        
        # Sort by Freq Desc
        params = []
        for i in range(len(mobile_points)):
            params.append((i, mobile_freqs[i]))
        params.sort(key=lambda x: x[1], reverse=True)
        
        # Centroids of current bins (from Fixed points)
        centroids = {}
        for b_id in range(num_bins):
            # Find fixed points in this bin
            fixed_in_bin = df_fixed[df_fixed['NormalizedDay'] == allowed_days[b_id]]
            if len(fixed_in_bin) > 0:
                c_pts = fixed_in_bin[['LATITUDE', 'LONGITUDE']].values
                c_pts[:, 1] *= 0.75
                centroids[b_id] = np.mean(c_pts, axis=0)
            else:
                 centroids[b_id] = np.array([depot_coords[0], depot_coords[1] * 0.75])
                 
        for p_local_idx, freq in params:
            p_coords = mobile_points[p_local_idx]
            p_coords_scaled = p_coords.copy()
            p_coords_scaled[1] *= 0.75
            
            # Find Best Bin
            best_bin = -1
            min_score = float('inf')
            
            # Target Load per bin
            total_load = np.sum(bin_loads) + np.sum(mobile_freqs)
            target = total_load / num_bins
            
            for b_id in range(num_bins):
                # Dist Score
                dist = np.linalg.norm(p_coords_scaled - centroids[b_id])
                
                # Load Penalty
                load = bin_loads[b_id]
                load_penalty = 0
                if load > target:
                    load_penalty = (load - target) * 10 # High penalty for overload
                
                score = dist + load_penalty
                
                if score < min_score:
                    min_score = score
                    best_bin = b_id
            
            # Assign
            bin_loads[best_bin] += freq
            d_str = allowed_days[best_bin]
            
            # If Freq 8/12/16 logic needed?
            # V9 handles multi-day.
            # Simplified: For Partial, we assign primary day.
            # If Freq 8, we need 2 days.
            # This simplified logic assigns 1 day. 
            # FIX: If Freq 8, we need Pattern Logic?
            # User said: "Partial... sadece en mantıksız %5...".
            # If a Freq 8 is among the %5, it needs to be reassigned fully.
            # Let's assume standard V9 Pattern logic for simple assignment:
            # If Freq 8, pick Best Pair.
            
            dates_assigned = [d_str]
            if freq == 8 and num_bins >= 4:
                 # Find pair
                 # e.g. if best is M, pair is R.
                 # Map: 0->3, 1->4, 2->5
                 try:
                     pair_idx = (best_bin + 3) % 6 # Simple MR TF WS logic
                     if pair_idx < num_bins:
                         dates_assigned.append(allowed_days[pair_idx])
                         bin_loads[pair_idx] += freq # approx
                 except: pass
                 
            for d_assign in dates_assigned:
                mobile_results.append({
                    'Index': mobile_indices[p_local_idx],
                    'Cluster': allowed_days.index(d_assign) if d_assign in allowed_days else 0,
                    'Day': d_assign,
                    'Lat': p_coords[0],
                    'Lon': p_coords[1],
                    'Freq': freq,
                    'ServiceTime': df_mobile.iloc[p_local_idx]['ParsedServiceTime']
                 })

        # Combiner
        res_df = pd.concat([pd.DataFrame(res_fixed), pd.DataFrame(mobile_results)], ignore_index=True)

    # --- 3. WEEK BALANCING (SHARED) ---
    res_df['Week'] = 1234
    
    # Helper for balanced spatial split (Same as WeekOnly/V9)
    def perform_balanced_split(subset_indices, df_source):
        if len(subset_indices) < 2: return list(subset_indices), []
        coords = df_source.loc[subset_indices, ['Lat', 'Lon']].values
        lat_min, lat_max = coords[:,0].min(), coords[:,0].max()
        lon_min, lon_max = coords[:,1].min(), coords[:,1].max()
        use_lat = (lat_max - lat_min) > (lon_max - lon_min)
        sort_col = 'Lat' if use_lat else 'Lon'
        sorted_indices = df_source.loc[subset_indices].sort_values(sort_col).index.tolist()
        mid = len(sorted_indices) // 2
        return sorted_indices[:mid], sorted_indices[mid:]

    for day in allowed_days:
        day_indices = res_df[res_df['Day'] == day].index
        if day_indices.empty: continue
        
        mask_f12 = (res_df['Day'] == day) & (res_df['Freq'].isin([1, 2]))
        f12_indices = res_df[mask_f12].index
        
        if len(f12_indices) == 0: continue
        
        group_a_indices, group_b_indices = perform_balanced_split(f12_indices, res_df)
        
        f1_group_a = []
        for idx in group_a_indices:
            freq = res_df.at[idx, 'Freq']
            if freq == 2: res_df.at[idx, 'Week'] = 13
            elif freq == 1:
                res_df.at[idx, 'Week'] = 1
                f1_group_a.append(idx)
                
        f1_group_b = []
        for idx in group_b_indices:
            freq = res_df.at[idx, 'Freq']
            if freq == 2: res_df.at[idx, 'Week'] = 24
            elif freq == 1:
                res_df.at[idx, 'Week'] = 2
                f1_group_b.append(idx)
                
        if f1_group_a:
            w1, w3 = perform_balanced_split(f1_group_a, res_df)
            res_df.loc[w3, 'Week'] = 3
            
        if f1_group_b:
            w2, w4 = perform_balanced_split(f1_group_b, res_df)
            res_df.loc[w4, 'Week'] = 4
            
    return res_df

# Main Runner (Simplified)
def run_optimization(input_file, output_file, config_map=None):
    # config_map: {territory_id: {strategy, pres_rate, allowed_days...}}
    t0 = time.time()
    df = load_and_preprocess_data(input_file)
    
    unique_territories = df['TERRITORY ID'].unique()
    all_results = []
    
    for tid in unique_territories:
        t_df = df[df['TERRITORY ID'] == tid].copy()
        
        # Get settings
        allowed_days = WORKING_DAYS
        pres_rate = 0.95
        
        if config_map and tid in config_map:
            cfg = config_map[tid]
            # Extra parsing if needed
            pres_rate = cfg.get('pres_rate', 0.95)
            # allowed_days = ... (passed separately or in config)
        
        # Try to parse depot if available in data? No, use global default
        depot = DEPOT_COORDS
        
        res_df = optimize_territory(tid, t_df, allowed_days=allowed_days, depot_coords=depot, preservation_rate=pres_rate)
        if not res_df.empty:
            all_results.append(res_df)
            
    if all_results:
        final_updates = pd.concat(all_results, ignore_index=True)
        original_df_full = load_with_engine(input_file)
        
        # Map: Index -> Week, Day
        idx_to_week = final_updates.set_index('Index')['Week'].to_dict()
        idx_to_day = final_updates.set_index('Index')['Day'].to_dict()
        
        def get_week(idx): return idx_to_week.get(idx, 1234)
        def get_day(idx): return idx_to_day.get(idx, '')
        
        original_df_full['WEEK'] = original_df_full.index.map(get_week)
        original_df_full['DAY'] = original_df_full.index.map(get_day) # Update Day for Partial
        
        original_df_full.to_excel(output_file, index=False)
        return True
    
    return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python optimization_engine_partial.py <input_xlsx> <output_xlsx> [rate]")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    # rate parsing if passed via CLI, else default
    
    success = run_optimization(input_file, output_file)
    if success:
        print("Optimization (Partial) complete.")
    else:
        print("Optimization failed.")
