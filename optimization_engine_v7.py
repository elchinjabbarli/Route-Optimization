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
import optimization_engine_week_only
import optimization_engine_partial
import math
from scipy.spatial.distance import cdist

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
    return df

# --- TSP HELPERS (Fast) ---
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

def solve_tsp_2opt_fast(dist_matrix, tour, max_iter=200):
    N = len(tour)
    if N < 4: return tour
    improved = True
    count = 0
    while improved and count < max_iter:
        improved = False
        count += 1
        for i in range(1, N - 2):
            for j in range(i + 1, N):
                if j - i == 1: continue
                if j == N: continue 
                
                A, B = tour[i-1], tour[i]
                C, D = tour[j-1], tour[j if j < N else 0]
                
                d_old = dist_matrix[A, B] + dist_matrix[C, tour[j]]
                d_new = dist_matrix[A, C] + dist_matrix[B, tour[j]]
                
                if d_new < d_old:
                    tour[i:j] = tour[i:j][::-1]
                    improved = True
    return tour

def optimize_territory(territory_id, territory_df, allowed_days=None, depot_coords=None):
    if allowed_days is None: allowed_days = WORKING_DAYS
    if depot_coords is None: depot_coords = DEPOT_COORDS
    
    points = territory_df[['LATITUDE', 'LONGITUDE']].values
    frequencies = territory_df['FREKANS'].values
    service_times = territory_df['ParsedServiceTime'].values
    indices = territory_df.index.values 
    
    N = len(points)
    num_bins = len(allowed_days)
    if num_bins == 0: num_bins = 1 # Safety
    
    print(f"DEBUG: Processing Territory {territory_id}, Size: {N}, Days: {allowed_days}")
    
    if N < num_bins:
        # Trivial pass-through
        territory_df['Day'] = allowed_days[0]
        territory_df['Cluster'] = 0
        territory_df['Week'] = 1234
        res_return = territory_df[['Day', 'Week', 'FREKANS', 'ParsedServiceTime', 'LATITUDE', 'LONGITUDE']].copy()
        res_return['Index'] = indices
        res_return['Freq'] = frequencies
        res_return['ServiceTime'] = service_times
        res_return['Cluster'] = 0
        return res_return

    # --- PROCESS HIGH FREQUENCY ORDERS (8, 12, 16) ---
    high_freq_results = []
    
    # Identify indices
    mask_high = territory_df['FREKANS'].isin([8, 12, 16])
    
    # Process 16
    idx_16 = territory_df[territory_df['FREKANS'] == 16].index
    for idx_val in idx_16:
        # Pattern: M, T, R, F
        # If 3 days (MWF): Downgrade to 12 -> All 3 
        
        assigned_days = []
        if num_bins >= 4: # Standard 6-day (M-Sat) or similar
            # Check if allowed_days contains M, T, R, F indices?
            # We map to allowed_days. 
            # 16 -> 0, 1, 3, 4 (M, T, R, F in standard M,T,W,R,F,U)
            # If standard: 0(M), 1(T), 3(R), 4(F)
            indices_16 = [0, 1, 3, 4]
            assigned_days = [allowed_days[i] for i in indices_16 if i < num_bins]
        else:
             # Downgrade to all available (typically 3)
             assigned_days = allowed_days[:]
             
        # Add a row for each day
        for d in assigned_days:
            high_freq_results.append({
                'Index': idx_val,
                'Cluster': -1, # Special
                'Day': d,
                'Lat': territory_df.at[idx_val, 'LATITUDE'],
                'Lon': territory_df.at[idx_val, 'LONGITUDE'],
                'Freq': 16,
                'ServiceTime': territory_df.at[idx_val, 'ParsedServiceTime']
            })
            
    # Process 12
    idx_12 = territory_df[territory_df['FREKANS'] == 12].index
    # Balance counters for 6-day split
    c_12_a = 0 # MWF
    c_12_b = 0 # TRS
    
    for idx_val in idx_12:
        assigned_days = []
        if num_bins >= 6:
            # Split MWF (0,2,4) vs TRS (1,3,5)
            if c_12_a <= c_12_b:
                indices_12 = [0, 2, 4]
                c_12_a += 1
            else:
                indices_12 = [1, 3, 5]
                c_12_b += 1
            assigned_days = [allowed_days[i] for i in indices_12]
        else:
            # All days (e.g. 3)
            assigned_days = allowed_days[:]
            
        for d in assigned_days:
            high_freq_results.append({
                'Index': idx_val,
                'Cluster': -1,
                'Day': d,
                'Lat': territory_df.at[idx_val, 'LATITUDE'],
                'Lon': territory_df.at[idx_val, 'LONGITUDE'],
                'Freq': 12,
                'ServiceTime': territory_df.at[idx_val, 'ParsedServiceTime']
            })

    # Process 8
    idx_8 = territory_df[territory_df['FREKANS'] == 8].index
    # Balance counters
    c_8_a = 0 # MR (0, 3)
    c_8_b = 0 # TF (1, 4)
    c_8_c = 0 # WS (2, 5) -- or TS? User said MR, TF, WS
    
    for idx_val in idx_8:
        assigned_days = []
        if num_bins >= 6:
            # 0,3 (MR) | 1,4 (TF) | 2,5 (WS - Wed Sat)
            # Find min load
            if c_8_a <= c_8_b and c_8_a <= c_8_c:
                indices_8 = [0, 3] # MR
                c_8_a += 1
            elif c_8_b <= c_8_a and c_8_b <= c_8_c:
                indices_8 = [1, 4] # TF 
                c_8_b += 1
            else:
                indices_8 = [2, 5] # WS
                c_8_c += 1
            assigned_days = [allowed_days[i] for i in indices_8]
        elif num_bins == 3:
            # Revert to Fixed: First + Last (e.g. Mon + Fri)
            assigned_days = [allowed_days[0], allowed_days[-1]]
        else:
            # Fallback 2 days
            assigned_days = allowed_days[:2]
            
        for d in assigned_days:
            high_freq_results.append({
                'Index': idx_val,
                'Cluster': -1,
                'Day': d,
                'Lat': territory_df.at[idx_val, 'LATITUDE'],
                'Lon': territory_df.at[idx_val, 'LONGITUDE'],
                'Freq': 8,
                'ServiceTime': territory_df.at[idx_val, 'ParsedServiceTime']
            })

    # Filter out High Freq from main logic
    if mask_high.any():
        territory_df_low = territory_df[~mask_high].copy()
        # Update inputs for clustering
        points = territory_df_low[['LATITUDE', 'LONGITUDE']].values
        frequencies = territory_df_low['FREKANS'].values
        service_times = territory_df_low['ParsedServiceTime'].values
        indices = territory_df_low.index.values # Important!
        N = len(points)
        
        # 0. PRE-CALCULATE LOAD FROM HIGH FREQ ASSIGNMENTS
        bin_loads = np.zeros(num_bins)
        for row in high_freq_results:
            d = row['Day']
            if d in allowed_days:
                d_idx = allowed_days.index(d)
                f = row['Freq']
                load_val = 4 
                bin_loads[d_idx] += load_val
                
    else:
        territory_df_low = territory_df
        # Dummy if no high freq
        bin_loads = np.zeros(num_bins)
    
    # If nothing left, return high results
    if len(territory_df_low) == 0:
        res_df = pd.DataFrame(high_freq_results)
        res_df['Week'] = 1234
        return res_df

    # --- PHASE 1: POLAR SWEEP (LOW FREQ) ---
    # 1. Use Depot as Center for Radial Sweep
    center_lat = depot_coords[0]
    center_lon = depot_coords[1]
    
    # 2. Calculate Angles
    deltas = points - np.array([center_lat, center_lon])
    angles = np.arctan2(deltas[:, 0], deltas[:, 1]) # lat=y, lon=x
    
    # 3. Sort by Angle
    sorted_order = np.argsort(angles)
    
    # 4. Sweep and Bin
    total_low_freq = np.sum(frequencies)
    total_high_freq = np.sum(bin_loads)
    target_load = (total_low_freq + total_high_freq) / float(num_bins)
    
    day_bins = {i: [] for i in range(num_bins)}
    
    # SORT BINS BY PRE-ASSIGNED LOAD (Ascending)
    bin_sequence = np.argsort(bin_loads)
    seq_ptr = 0
    current_day = bin_sequence[seq_ptr]
    current_load = bin_loads[current_day]
    
    for idx_ptr in sorted_order:
        freq = frequencies[idx_ptr]
        
        # Check if current bin is full
        if seq_ptr < (num_bins - 1) and current_load + (freq / 2) > target_load:
            seq_ptr += 1
            current_day = bin_sequence[seq_ptr]
            current_load = bin_loads[current_day]
            
        day_bins[current_day].append(idx_ptr)
        current_load += freq

    # --- PHASE 1.5: DAY RE-MAPPING (OVERLAP/HABIT PRESERVATION) ---
    cid_to_day_label = {i: allowed_days[i] for i in range(num_bins)}
    
    # ONLY perform re-mapping if NO High Freq orders exist.
    if not mask_high.any() and 'DAY' in territory_df.columns:
        original_days_list = territory_df['DAY'].values
        overlap_matrix = np.zeros((num_bins, num_bins), dtype=int)
        
        for cid, indices_list in day_bins.items():
            if not indices_list: continue
            cluster_org_days = original_days_list[indices_list]
            
            for day_val in cluster_org_days:
                if day_val in allowed_days:
                    d_idx = allowed_days.index(day_val)
                    overlap_matrix[cid, d_idx] += 1
                    
        # Greedy Assignment (Max Overlap)
        assignments = {}
        assigned_clusters = set()
        assigned_days_idx = set()
        
        options = []
        for c in range(num_bins):
            for d in range(num_bins):
                options.append( (c, d, overlap_matrix[c, d]) )
        
        options.sort(key=lambda x: x[2], reverse=True)
        
        for c, d, count in options:
            if c not in assigned_clusters and d not in assigned_days_idx:
                assignments[c] = allowed_days[d]
                assigned_clusters.add(c)
                assigned_days_idx.add(d)
        
        remaining_clusters = [c for c in range(num_bins) if c not in assigned_clusters]
        remaining_days_idx = [d for d in range(num_bins) if d not in assigned_days_idx]
        for c, d in zip(remaining_clusters, remaining_days_idx):
            assignments[c] = allowed_days[d]
            
        cid_to_day_label = assignments

    # --- PHASE 2: TSP PER BIN ---
    final_rows = []
    
    for day_id in range(num_bins):
        day_str = cid_to_day_label.get(day_id, allowed_days[day_id])
        bin_indices = day_bins[day_id]
        
        if not bin_indices: continue
            
        # Get points
        subset_points = points[bin_indices]
        subset_freqs = frequencies[bin_indices]
        
        # Fast TSP
        # Precompute dists
        scaled = subset_points.copy()
        scaled[:, 1] *= 0.75 # Cos(41) correction
        dist_mat = cdist(scaled, scaled, metric='euclidean')
        
        tour = solve_tsp_nearest_neighbor_fast(dist_mat)
        if len(tour) < 300:
             tour = solve_tsp_2opt_fast(dist_mat, tour)
             
        # Reconstruct
        for tour_idx in tour:
            orig_ptr = bin_indices[tour_idx]
            final_rows.append({
                'Index': indices[orig_ptr],
                'Cluster': day_id,
                'Day': day_str,
                'Lat': points[orig_ptr][0],
                'Lon': points[orig_ptr][1],
                'Freq': frequencies[orig_ptr],
                'ServiceTime': service_times[orig_ptr]
            })
            
    res_df = pd.DataFrame(final_rows)
    
    # Constraint Check: Did we drop anyone?
    if len(res_df) != len(territory_df):
        print(f"CRITICAL WARNING: Dropped rows? Input {len(territory_df)}, Output {len(res_df)}")
        
    # --- WEEKLY LOGIC (BALANCED SPATIAL SPLIT) ---
    res_df['Week'] = 1234
    
    # Helper for balanced spatial split
    def perform_balanced_split(subset_indices, df_source):
        if len(subset_indices) < 2: 
            return list(subset_indices), []
            
        coords = df_source.loc[subset_indices, ['Lat', 'Lon']].values
        lat_min, lat_max = coords[:,0].min(), coords[:,0].max()
        lon_min, lon_max = coords[:,1].min(), coords[:,1].max()
        
        # Determine dominant axis
        use_lat = (lat_max - lat_min) > (lon_max - lon_min)
        sort_col = 'Lat' if use_lat else 'Lon'
        
        sorted_indices = df_source.loc[subset_indices].sort_values(sort_col).index.tolist()
        mid = len(sorted_indices) // 2
        return sorted_indices[:mid], sorted_indices[mid:]

    for day in allowed_days:
        day_indices = res_df[res_df['Day'] == day].index
        if day_indices.empty: continue
        
        # Select Freq 1 and 2
        mask_f12 = (res_df['Day'] == day) & (res_df['Freq'].isin([1, 2]))
        f12_indices = res_df[mask_f12].index
        
        if len(f12_indices) == 0: continue
        
        # 1. Main Balanced Split: Group A (Week 1/3 & 13) vs Group B (Week 2/4 & 24)
        group_a_indices, group_b_indices = perform_balanced_split(f12_indices, res_df)
        
        # 2. Assign Initial Weeks based on Group
        
        # Process Group A (Zone 1)
        f1_group_a = []
        for idx in group_a_indices:
            freq = res_df.at[idx, 'Freq']
            if freq == 2:
                res_df.at[idx, 'Week'] = 13
            elif freq == 1:
                res_df.at[idx, 'Week'] = 1
                f1_group_a.append(idx)
                
        # Process Group B (Zone 2)
        f1_group_b = []
        for idx in group_b_indices:
            freq = res_df.at[idx, 'Freq']
            if freq == 2:
                res_df.at[idx, 'Week'] = 24
            elif freq == 1:
                res_df.at[idx, 'Week'] = 2
                f1_group_b.append(idx)
                
        # 3. Sub-Split Freq 1s in Group A -> Week 1 vs Week 3
        # Split half to W3, keep half in W1
        # To minimize distance changes, we can split again spatially
        w1_keep, w3_move = perform_balanced_split(f1_group_a, res_df)
        for idx in w1_keep: res_df.at[idx, 'Week'] = 1
        for idx in w3_move: res_df.at[idx, 'Week'] = 3

        # 4. Sub-Split Freq 1s in Group B -> Week 2 vs Week 4
        w2_keep, w4_move = perform_balanced_split(f1_group_b, res_df)
        for idx in w2_keep: res_df.at[idx, 'Week'] = 2
        for idx in w4_move: res_df.at[idx, 'Week'] = 4
    
    # Merge High Freq Results
    if high_freq_results:
        df_high = pd.DataFrame(high_freq_results)
        df_high['Week'] = 1234
        res_df = pd.concat([res_df, df_high], ignore_index=True)

    return res_df


def run_optimization(input_file, output_file, config_data=None, territory_config=None):
    print(f"DEBUG: Starting V7 (Angular Sweep) for {input_file}")
    try:
        t0 = time.time()
        df = load_and_preprocess_data(input_file)
        unique_territories = df['TERRITORY ID'].unique()
        
        # Parse Config
        config_map = {}
        if config_data:
            # Check if it's the new list-of-dicts format
            if isinstance(config_data, list) and len(config_data) > 0 and isinstance(config_data[0], dict):
                 for item in config_data:
                     config_map[str(item['id'])] = item
            # Backward compatibility (list of strings)
            elif isinstance(config_data, list):
                 for tid in config_data:
                     config_map[str(tid)] = {'id': str(tid), 'allowed_days': WORKING_DAYS}
        
        all_results = []
        for tid in unique_territories:
            tid_str = str(tid)
            # If config is present, filter by it
            if config_map and tid_str not in config_map:
                continue
                
            # Get Allowed Days for this territory
            allowed_days = WORKING_DAYS
            depot_coords = DEPOT_COORDS
            strategy = "Standard"
            pres_rate = 0.90
            
            if config_map and tid_str in config_map:
                cfg = config_map[tid_str]
                if 'allowed_days' in cfg: allowed_days = cfg['allowed_days']

            if territory_config and tid_str in territory_config:
                t_cfg = territory_config[tid_str]
                if 'depot_lat' in t_cfg and 'depot_lon' in t_cfg:
                    try:
                        depot_coords = (float(t_cfg['depot_lat']), float(t_cfg['depot_lon']))
                    except:
                        pass
                if 'strategy' in t_cfg:
                    strategy = t_cfg['strategy']
                if 'pres_rate' in t_cfg:
                    try: pres_rate = float(t_cfg['pres_rate'])
                    except: pass
            
            print(f"DEBUG: V7 Processing {tid} with Strategy={strategy}")
            
            if strategy == "Week Only" or strategy == "WeekOnly":
                optimized = optimization_engine_week_only.optimize_territory(tid, df[df['TERRITORY ID'] == tid].copy(), allowed_days, depot_coords)
            elif strategy == "Partial":
                optimized = optimization_engine_partial.optimize_territory(tid, df[df['TERRITORY ID'] == tid].copy(), allowed_days, depot_coords, preservation_rate=pres_rate)
            else:
                optimized = optimize_territory(tid, df[df['TERRITORY ID'] == tid], allowed_days, depot_coords)
            
            if not optimized.empty: all_results.append(optimized)
        
        if not all_results: 
            print("DEBUG: No territories optimized (all skipped or empty). Returning original.")
            original_df_full = load_with_engine(input_file)
            original_df_full.to_excel(output_file, index=False)
            return True
        
        final_updates = pd.concat(all_results, ignore_index=True)
        print(f"DEBUG: Optimization finished in {time.time()-t0:.2f}s")
        
        if len(final_updates) != len(df):
             # Expected mismatch if expanding rows (High Freq) or dropping
             pass 

        print("DEBUG: Reloading for update (Expansion Mode)...")
        original_df_full = load_with_engine(input_file)
        
        # 1. Identify rows that were optimized (by Index)
        optimized_indices = final_updates['Index'].unique()
        
        # 2. Get metadata from original for these rows
        # Prepare metadata dataframe (indexed by Index)
        df_meta = original_df_full.loc[optimized_indices].copy()
        
        # 3. Merge
        # final_updates has correct Day, Week. 
        # But final_updates has multiple rows per Index (Split Days).
        # We need to AGGREGATE them into a single row before hydration if "Single ID" is required.
        
        def agg_row(x):
            try:
                # 1. Day Aggregation
                days_found = set()
                for d in x['Day']:
                    d_str = str(d).strip().upper()
                    # 1. Check for single chars (M, T, W...)
                    if d_str == 'M': days_found.add('M')
                    elif d_str == 'T': days_found.add('T')
                    elif d_str == 'W': days_found.add('W')
                    elif d_str == 'R': days_found.add('R')
                    elif d_str == 'F': days_found.add('F')
                    elif d_str == 'U': days_found.add('U')
                    elif d_str == 'S': days_found.add('S')
                    
                    # 2. Check for Number-Name format (1-PAZARTESI)
                    elif '1' in d_str and '-' in d_str: days_found.add('M')
                    elif '2' in d_str and '-' in d_str: days_found.add('T')
                    elif '3' in d_str and '-' in d_str: days_found.add('W')
                    elif '4' in d_str and '-' in d_str: days_found.add('R')
                    elif '5' in d_str and '-' in d_str: days_found.add('F')
                    elif '6' in d_str and '-' in d_str: days_found.add('U')
                    elif '7' in d_str and '-' in d_str: days_found.add('S')
                    
                    # 3. Name Fallback
                    elif 'PAZARTESI' in d_str or 'MONDAY' in d_str: days_found.add('M')
                    elif 'SALI' in d_str or 'TUESDAY' in d_str: days_found.add('T')
                    elif 'ÇARŞAMBA' in d_str or 'WEDNESDAY' in d_str: days_found.add('W')
                    elif 'PERŞEMBE' in d_str or 'THURSDAY' in d_str: days_found.add('R')
                    elif 'CUMA' in d_str or 'FRIDAY' in d_str: days_found.add('F')
                    elif 'CUMARTESI' in d_str or 'SATURDAY' in d_str: days_found.add('U')
                    elif 'PAZAR' in d_str or 'SUNDAY' in d_str: days_found.add('S')
                
                # Sort: M, T, W, R, F, U, S
                order = ['M', 'T', 'W', 'R', 'F', 'U', 'S']
                sorted_chars = sorted(list(days_found), key=lambda c: order.index(c) if c in order else 99)
                day_code = "".join(sorted_chars) # e.g. "MF"
                
                # 2. Week Aggregation
                unique_weeks = sorted(list(set(x['Week'].astype(str))))
                if len(unique_weeks) == 1:
                    w_str = unique_weeks[0]
                else:
                    if any('1234' in w for w in unique_weeks):
                        w_str = "1234"
                    else:
                         w_str = ",".join(unique_weeks)
                
                res = x.iloc[0].copy()
                res['Day'] = day_code
                res['Week'] = w_str
                return res
            except Exception as e:
                return x.iloc[0]

        # Aggregate final_updates by Index
        final_updates_agg = final_updates.groupby('Index').apply(agg_row).reset_index(drop=True)
        final_updates = final_updates_agg 

        # Rename original cols to avoid conflict if needed, or drop them
        if 'DAY' in df_meta.columns: df_meta = df_meta.drop(columns=['DAY'])
        if 'WEEK' in df_meta.columns: df_meta = df_meta.drop(columns=['WEEK'])
        
        # Perform Merge: final_updates LEFT JOIN df_meta
        df_hydrated = pd.merge(final_updates, df_meta, left_on='Index', right_index=True, how='left')
        
        # Map columns back to standard names
        df_hydrated['DAY'] = df_hydrated['Day']
        df_hydrated['WEEK'] = df_hydrated['Week']
        
        # 4. Get Unchanged Parts of Original DF
        # Rows whose index was NOT optimized
        df_unchanged = original_df_full[~original_df_full.index.isin(optimized_indices)]
        
        # 5. Concatenate
        final_df = pd.concat([df_unchanged, df_hydrated], ignore_index=True)
        
        # 6. Save
        final_df.to_excel(output_file, index=False)
        print(f"DEBUG: Done. Output Rows: {len(final_df)}")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e
