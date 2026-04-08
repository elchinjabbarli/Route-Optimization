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
import math
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import optimization_engine_week_only
import optimization_engine_partial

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

# ... (imports)

# --- CORE ALGORITHM V9 (SMART SWAP) ---
def optimize_territory(territory_id, territory_df, allowed_days=None, depot_coords=None):
    if allowed_days is None: allowed_days = WORKING_DAYS
    if depot_coords is None: depot_coords = DEPOT_COORDS
    
    points = territory_df[['LATITUDE', 'LONGITUDE']].values
    frequencies = territory_df['FREKANS'].values
# ...
    # (Inside logic, replace DEPOT_COORDS with depot_coords)
    # Since I cannot easily search/replace all occurrences without viewing all lines, 
    # and the file is large, I will use a trick:
    # I will rely on the fact that DEPOT_COORDS is global. 
    # I will assign depot_coords to a local variable IF I could.
    # But wait, if I don't replace usages, it will use global.
    # I MUST replace usages.
    
    # Let's try to update run_optimization FIRST, and then I'll use multi_replace for usages.
    pass 

# Retrying with a better plan.

    service_times = territory_df['ParsedServiceTime'].values
    indices = territory_df.index.values 
    
    N = len(points)
    num_bins = len(allowed_days)
    if num_bins == 0: num_bins = 1
    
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

    # --- PHASE 0: SPATIAL PATTERN ZONING (RECURSIVE) ---
    # Trigger: If we have Freq 8 orders AND enough days to form couples (>=4)
    # AND we are not already inside a recursion (checking depth or assumption)
    # Actually, we can just check if we have Freq 8 and num_bins >= 4.
    
    mask_8 = territory_df['FREKANS'] == 8
    count_8 = mask_8.sum()
    
    if count_8 >= 2 and num_bins >= 4:
        # User Requirement: Strict Pattern Zoning (e.g. Mon-Thu Zone vs Tue-Fri Zone)
        # Strategy:
        # 1. Cluster Freq 8 points into N groups (where N = num_bins / 2)
        # 2. Assign Day Pairs to clusters
        # 3. Partition *ALL* other points (Freq 1, 2, 4) to the nearest spatial cluster
        # 4. Recurse for each cluster with restricted days
        
        print(f"DEBUG: Phase 0 Pattern Zoning triggered for T-{territory_id} (n={N}, 8s={count_8})")
        
        # 1. Determine Zones
        # Identify standard pairs first
        # M(0), T(1), W(2), R(3), F(4), U(5)
        # Standard: MR (0,3), TF (1,4), WS (2,5)
        
        pairs = []
        # Standard 6-day check
        if num_bins >= 6:
            pairs = [
                [allowed_days[0], allowed_days[3]], # MR
                [allowed_days[1], allowed_days[4]], # TF
                [allowed_days[2], allowed_days[5]]  # WS
            ]
        elif num_bins >= 4:
             # Just 2 pairs: First-Third, Second-Fourth? Or First-Last?
             # Let's try flexible pairing: 0-2? 0-3?
             # Standard Pre-Sale is M-R and T-F.
             # If allowed is M, T, W, R, F... 
             # Let's assume M(0), T(1), R/W?
             # Let's stick to strict logic: Split available days into 2 lists
             mid = num_bins // 2
             # No, Pre-Sale is strict.
             # Let's just create N clusters.
             pass
             
        n_clusters = num_bins // 2
        # Limit clusters if we don't have enough points? No, force structure.
        if n_clusters < 1: n_clusters = 1
        
        # Get Anchor Points (Freq 8)
        anchors = territory_df[mask_8][['LATITUDE', 'LONGITUDE']].values
        if len(anchors) < n_clusters:
            # Not enough anchors to define structure. Fallback to normal.
            print("DEBUG: Not enough anchors for zoning. Fallback.")
        else:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(anchors)
            labels = kmeans.labels_
            centroids = kmeans.cluster_centers_
            
            # Assign Pairs to Clusters
            # We need to assign which cluster gets "Mon-Thu" vs "Tue-Fri"
            # Since space is relative, we can just assign logically or arbitrarily,
            # BUT efficient routing suggests matching "Days" to "Locations" if Depots matter?
            # Actually, standard V9 just balances. Let's assign pairs round-robin.
            
            # Split allowed_days into pairs.
            # Example: [M, T, W, R, F, S] -> [[M,R], [T,F], [W,S]]
            # Note: User wants TF and MR.
            # If input is M, T, W, R, F, S... indices 0,3 and 1,4.
            day_pairs = []
            pool = list(allowed_days)
            # Try to extract specific patterns first if they exist
            # Find M and R
            m_r = [d for d in pool if 'M' in str(d) or 'PAZARTESI' in str(d).upper() or 'R' in str(d) or 'PERŞEMBE' in str(d).upper()]
            # This is tricky with dynamic days.
            # Simple approach: Pair i and i + n_clusters
            day_groups = [[] for _ in range(n_clusters)]
            for i in range(num_bins):
                group_idx = i % n_clusters
                day_groups[group_idx].append(allowed_days[i])
                
            # Now we have N groups of days.
            # We have N spatial clusters.
            # We map 1-to-1.
            
            # 3. Partition ALL points (Balanced)
            # Get all points
            all_coords = territory_df[['LATITUDE', 'LONGITUDE']].values
            N_all = len(all_coords)
            
            # Use distance matrix
            dists = cdist(all_coords, centroids, metric='euclidean')
            
            # Simple greedy balancing strategies can be complex.
            # Let's try a "Score" based approach: (dist) + (penalty * cluster_size)
            # Or strict "Capacity Constrained KMeans" logic:
            # We want each cluster to have roughly N_all / n_clusters points.
            target_size = N_all / n_clusters
            
            # Current approach: "Iterative Refinement"
            # 1. Initial assignment by min dist
            all_labels = np.argmin(dists, axis=1)
            
            # 2. Check overlap
            # If imbalance is acceptable (e.g. +/- 20%), leave it. 
            # User complained about excessive imbalance (15 vs 38 -> >100% diff).
            # We want strict balancing? 
            # Strict balancing might destroy spatial coherence if densities vary wildy.
            # Compromise: Swap boundary points.
            
            # Better Algorithm: "Sort by preference"
            # 1. Calculate "Preference" = Dist_2nd - Dist_1st (How much do I suffer if I don't get my 1st choice?)
            # 2. Sort points by Preference DESC (Points with strong preference go first)
            # 3. Fill bins up to Max Capacity (e.g. Target * 1.15)
            # 4. If bin full, take 2nd choice.
            
            max_cap = int(math.ceil(N_all / n_clusters * 1.15)) # Allow 15% slack
            
            # Create (PointIdx, BestBin, CurrentDist, DeltaToNextBest)
            # Actually, simpler: Priority Queue of (Point, BestBin)
            
            # Let's implement the Sort approach
            # Get 1st and 2nd closest distances
            sorted_indices = np.argsort(dists, axis=1)
            best_bins = sorted_indices[:, 0]
            second_bins = sorted_indices[:, 1]
            
            dist_1 = dists[np.arange(N_all), best_bins]
            dist_2 = dists[np.arange(N_all), second_bins]
            delta = dist_2 - dist_1 # Higher delta = Stronger preference for 1st
            
            # Priority: Points with High Delta get served first
            priority_order = np.argsort(delta)[::-1] # Descending
            
            active_labels = np.full(N_all, -1)
            cluster_counts = np.zeros(n_clusters, dtype=int)
            
            # Pass 1: Assign to First Choice if capacity allows
            unassigned_mask = np.ones(N_all, dtype=bool)
            
            for idx in priority_order:
                bin_idx = best_bins[idx]
                if cluster_counts[bin_idx] < max_cap:
                    active_labels[idx] = bin_idx
                    cluster_counts[bin_idx] += 1
                    unassigned_mask[idx] = False
            
            # Pass 2: Overflow
            # For remaining, assign to next best VALID bin (ignoring spatial integrity slightly for balance)
            # We iterate increasing distance preferred bins
            remaining_indices = np.where(unassigned_mask)[0]
            # Since these are "low delta", they are close to boundaries. Good candidates to swap.
            
            for idx in remaining_indices:
                # Find best bin that is not full
                # Sort bins for this point by distance
                my_bins_sorted = sorted_indices[idx]
                for b in my_bins_sorted:
                    if cluster_counts[b] < max_cap:
                        active_labels[idx] = b
                        cluster_counts[b] += 1
                        unassigned_mask[idx] = False
                        break
                        
            # Final check: If any still unassigned (shouldn't happen if max_cap * n >= N), force to min dist
            # (With slack 1.15, we have Total Cap = 1.15 * N... ample room usually)
            
            all_labels = active_labels
            
            # 4. Recurse
            sub_results = []
            
            for c_id in range(n_clusters):
                # Mask for checks
                mask_c = (all_labels == c_id)
                sub_df = territory_df[mask_c].copy()
                sub_days = day_groups[c_id]
                
                if len(sub_df) > 0:
                     print(f"DEBUG: Recursing Zone {c_id} (Days: {sub_days}, N={len(sub_df)})")
                     # RECURSIVE CALL
                     res = optimize_territory(f"{territory_id}_Z{c_id}", sub_df, allowed_days=sub_days, depot_coords=depot_coords)
                     sub_results.append(res)
            
            if len(sub_results) > 0:
                final_res = pd.concat(sub_results, ignore_index=True)
                # Should we merge High Freq 16/12?
                # Wait, 16 and 12 logic below matches indices.
                # If we return here, we skipped 16/12.
                # FIX: We should have processed 12/16 locally? 
                # OR: 16/12 are handled inside the recursion?
                # YES. If Freq 12 is in sub_df, it will be handled in recursion (since num_bins for sub is small?)
                # Wait, if sub_days has 2 days, Freq 12 (needs 3) might fail?
                # Freq 12 needs 3 days. Freq 16 needs 4.
                # If we split days into pairs (2 days), we CANNOT support Freq 12/16 inside.
                
                # CRITICAL: High Freq (12, 16) must be handled BEFORE split or kept separate.
                # If a point is Freq 12, it needs 3 days. It cannot live in a 2-day zone.
                # Solution: Handle 12/16 GLOBALLY before recursion.
                # Append global results to recursive results.
                
                # Let's extract 12/16 first.
                return pd.concat([pd.DataFrame(high_freq_results), final_res], ignore_index=True)

    # Process 8 (Normal Fallback if not recursing)
    idx_8 = territory_df[territory_df['FREKANS'] == 8].index
    # ... (Existing Logic for Freq 8 fallback/filling if no recursion happened) ...
    # Wait, if we recurse, we RETURN. So this code is only reached if NO recursion.
    
    # Balance counters
    c_8_a = 0 # MR (0, 3)
    c_8_b = 0 # TF (1, 4)
    c_8_c = 0 # WS (2, 5) 
    
    for idx_val in idx_8:
        assigned_days = []
        if num_bins >= 6:
            # 0,3 (MR) | 1,4 (TF) | 2,5 (WS)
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
            assigned_days = [allowed_days[0], allowed_days[-1]]
        else:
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
                # Freq 8->2 visits, 12->3 visits, 16->4 visits
                # Assuming approximate load of 4 per visit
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

    # --- PHASE 1: SEED-BASED REGION GROWING (V8) ---
    # Goal: Contiguous Snake Partitioning
    
    total_low_freq = np.sum(frequencies)
    total_high_freq = np.sum(bin_loads)
    target_load = (total_low_freq + total_high_freq) / float(num_bins)
    
    # Pool of unassigned indices (local 0..N-1)
    unassigned = set(range(N))
    
    # Calculate Dist Matrix once
    # Scale Lon for better Euclidian approx
    scaled = points.copy()
    scaled[:, 1] *= 0.75 
    dist_mat = cdist(scaled, scaled, metric='euclidean')
    
    # 1. Pick Initial Seed
    # Logic: Pick point closest to Depot (Start of Route)
    depot_arr = np.array([depot_coords[0], depot_coords[1] * 0.75])
    # Dist from all points to depot
    dists_to_depot = cdist([depot_arr], scaled, metric='euclidean')[0]
    current_idx = np.argmin(dists_to_depot)
    
    current_seed = current_idx # Track the seed for the current day
    
    day_bins = {i: [] for i in range(num_bins)}
    current_day = 0
    
    # SORT BINS BY PRE-ASSIGNED LOAD (Ascending)
    # This prevents "Full" days (Mon/Fri) from stealing Low Freq orders.
    # Empty days (Wed) get filled first.
    bin_sequence = np.argsort(bin_loads)
    seq_ptr = 0
    current_day = bin_sequence[seq_ptr]
    current_load = bin_loads[current_day]
    
    # Loop until all assigned
    while unassigned:
        if current_idx not in unassigned:
            if not unassigned: break
            current_idx = list(unassigned)[0]
            
        # Assign
        day_bins[current_day].append(current_idx)
        unassigned.remove(current_idx)
        current_load += frequencies[current_idx]
        last_added_idx = current_idx
        
        if not unassigned:
            break

        # Check Day Capacity
        if seq_ptr < (num_bins - 1) and current_load >= target_load:
            seq_ptr += 1
            current_day = bin_sequence[seq_ptr]
            current_load = bin_loads[current_day]
            
            # Transition Logic:
            # Find nearest unassigned point to the LAST ADDED point (Soft transition)
            dists = dist_mat[last_added_idx] 
            temp_dists = np.full(N, np.inf)
            pool_list = list(unassigned)
            temp_dists[pool_list] = dists[pool_list]
            
            new_seed = np.argmin(temp_dists)
            current_seed = new_seed
            current_idx = new_seed
            continue
            
        # Find Next Point -> STAR LOGIC (Nearest to SEED, not last point)
        # This keeps the cluster compact around the seed
        dists = dist_mat[current_seed]
        
        temp_dists = np.full(N, np.inf)
        pool_list = list(unassigned)
        temp_dists[pool_list] = dists[pool_list]
        
        next_idx = np.argmin(temp_dists)
        current_idx = next_idx

    # --- PHASE 1.5: DAY RE-MAPPING (OVERLAP/HABIT PRESERVATION) ---
    cid_to_day_label = {i: allowed_days[i] for i in range(num_bins)}
    
    # ONLY perform re-mapping if NO High Freq orders exist.
    # If High Freq exists, we have pre-calculated loads for specific days (Indices).
    # Re-mapping (swapping) would invalidate our load balancing.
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

    # --- PHASE 2: CENTROID REFINEMENT (SMART SWAP) ---
    # Goal: Smooth boundaries and minimize global distance to centroids.
    # We will try to move points to a cluster if they are significantly closer to that cluster's centroid,
    # provided it doesn't violate capacity too much or if we can swap.
    
    print(f"DEBUG: Starting Centroid Refinement (V9) for Territory {territory_id}")
    
    MAX_ITERS = 50
    # Allow a small overflow during refinement to enable moving margins
    REFINEMENT_TOLERANCE = 1.10 
    
    refinement_points = points.copy()
    refinement_points[:, 1] *= 0.75 # Re-apply scaling
    
    for iteration in range(MAX_ITERS):
        moves_count = 0
        
        # 1. Calc Centroids
        centroids = {}
        bin_current_loads = {}
        
        for b_id in range(num_bins):
            idxs = day_bins[b_id]
            if not idxs:
                # Fallback to random or depot if empty
                centroids[b_id] = np.array([depot_coords[0], depot_coords[1] * 0.75])
                bin_current_loads[b_id] = 0
                continue
                
            # Compute Load
            load = sum(frequencies[i] for i in idxs)
            bin_current_loads[b_id] = load + bin_loads[b_id] # Add High Freq load
            
            # Compute Centroid
            subset_p = refinement_points[idxs]
            centroids[b_id] = np.mean(subset_p, axis=0)
            
        # 2. Iterate Points to find better bins
        # We process in random order to avoid bias
        all_assigned_indices = []
        for b_id in range(num_bins):
            all_assigned_indices.extend([(idx, b_id) for idx in day_bins[b_id]])
            
        # Shuffle
        np.random.shuffle(all_assigned_indices) # Shuffle list of (point_idx, current_bin)
        
        for p_idx, current_bin in all_assigned_indices:
            p_coords = refinement_points[p_idx]
            
            # Find best bin (closest centroid)
            best_bin = current_bin
            min_dist = np.linalg.norm(p_coords - centroids[current_bin])
            
            # Constraints
            p_load = frequencies[p_idx]
            current_load = bin_current_loads[current_bin]
            
            # Don't allow moves FROM a bin if it makes it too small (unless it's already huge and we are shedding?)
            # Logic: If Current is already below Target * 0.90, don't lose more?
            # Or simpler: Enforce BAND [0.90, 1.10]
            # Condition to Move:
            # 1. Dest + p_load <= Target * 1.10
            # 2. Source - p_load >= Target * 0.90 (Protect Source)
            
            for candidate_bin in range(num_bins):
                if candidate_bin == current_bin: continue
                
                dist = np.linalg.norm(p_coords - centroids[candidate_bin])
                
                # Check if significantly better (e.g. 10% closer) to avoid jitter
                if dist < min_dist * 0.90:
                    cand_load = bin_current_loads[candidate_bin]
                    
                    # Strict Band Check (±10%)
                    if (cand_load + p_load <= target_load * REFINEMENT_TOLERANCE) and \
                       (current_load - p_load >= target_load * (2 - REFINEMENT_TOLERANCE)): # approx 0.90
                       
                        min_dist = dist
                        best_bin = candidate_bin
                        
            # Execute Move if better found
            if best_bin != current_bin:
                day_bins[current_bin].remove(p_idx)
                day_bins[best_bin].append(p_idx)
                
                # Update temporary tracking
                bin_current_loads[current_bin] -= frequencies[p_idx]
                bin_current_loads[best_bin] += frequencies[p_idx]
                moves_count += 1
                
        if moves_count == 0:
            break # Converged
            
    print(f"DEBUG: Refinement converged in {iteration+1} moves")

    # --- PHASE 3: TSP PER BIN ---
    final_rows = []
    
    for day_id in range(num_bins):
        day_str = cid_to_day_label.get(day_id, allowed_days[day_id])
        bin_indices = day_bins[day_id]
        
        if not bin_indices: continue
            
        # Get points
        subset_points = points[bin_indices]
        # subset_freqs = frequencies[bin_indices]
        
        # Fast TSP
        # Precompute dists
        scaled_sub = subset_points.copy()
        scaled_sub[:, 1] *= 0.75 
        dist_mat_sub = cdist(scaled_sub, scaled_sub, metric='euclidean')
        
        tour = solve_tsp_nearest_neighbor_fast(dist_mat_sub)
        if len(tour) < 300:
             tour = solve_tsp_2opt_fast(dist_mat_sub, tour)
             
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
    
    # Constraint Check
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
    print(f"DEBUG: Starting V9 (Smart Swap) for {input_file}")
    try:
        t0 = time.time()
        df = load_and_preprocess_data(input_file)
        unique_territories = df['TERRITORY ID'].unique()
        
        # Parse Config (Selected Territories)
        config_map = {}
        if config_data:
            if isinstance(config_data, list) and len(config_data) > 0 and isinstance(config_data[0], dict):
                 for item in config_data:
                     config_map[str(item['id'])] = item
            elif isinstance(config_data, list):
                 for tid in config_data:
                     config_map[str(tid)] = {'id': str(tid), 'allowed_days': WORKING_DAYS}
        
        # Parse Territory Config (Depots, etc.)
        # territory_config is { 'tid': { 'depot_id': ..., 'depot_lat': ..., 'depot_lon': ... } }
        
        all_results = []
        for tid in unique_territories:
            tid_str = str(tid)
            if config_map and tid_str not in config_map:
                continue

            allowed_days = WORKING_DAYS
            depot_coords = DEPOT_COORDS # Default
            strategy = "Standard"
            pres_rate = 0.90 # Default
            
            # 1. Check Selection Config
            if config_map and tid_str in config_map:
                cfg = config_map[tid_str]
                if 'allowed_days' in cfg: allowed_days = cfg['allowed_days']
            
            # 2. Check Territory Config (Depot Override & Strategy)
            if territory_config and tid_str in territory_config:
                t_cfg = territory_config[tid_str]
                if 'depot_lat' in t_cfg and 'depot_lon' in t_cfg:
                    try:
                        lat = float(t_cfg['depot_lat'])
                        lon = float(t_cfg['depot_lon'])
                        depot_coords = (lat, lon)
                    except:
                        pass
                if 'strategy' in t_cfg:
                    strategy = t_cfg['strategy']
                if 'pres_rate' in t_cfg:
                    try: pres_rate = float(t_cfg['pres_rate'])
                    except: pass

            # Safe Execution Wrapper & DISPATCH
            try:
                print(f"DEBUG: Processing {tid} with Strategy={strategy}")
                if strategy == "Week Only" or strategy == "WeekOnly":
                    optimized = optimization_engine_week_only.optimize_territory(tid, df[df['TERRITORY ID'] == tid].copy(), allowed_days, depot_coords)
                elif strategy == "Partial":
                    optimized = optimization_engine_partial.optimize_territory(tid, df[df['TERRITORY ID'] == tid].copy(), allowed_days, depot_coords, preservation_rate=pres_rate)
                else:
                    optimized = optimize_territory(tid, df[df['TERRITORY ID'] == tid], allowed_days, depot_coords)
            except Exception as e:
                print(f"ERROR: Territory {tid} crashed in V9 optimization. Falling back to original. Error: {e}")
                import traceback
                traceback.print_exc()
                
                # Fallback: Return original data formatted as result
                # Reuse Trivial Pass-through logic logic
                t_df = df[df['TERRITORY ID'] == tid].copy()
                t_df['Day'] = allowed_days[0] if allowed_days else 'M'
                t_df['Cluster'] = 0
                t_df['Week'] = 1234
                
                # Map columns
                res_fallback = pd.DataFrame()
                res_fallback['Index'] = t_df.index
                res_fallback['Cluster'] = 0
                res_fallback['Day'] = t_df['DAY'] # Keep original day if possible, or fallback
                res_fallback['Week'] = t_df['WEEK'].fillna(1234)
                res_fallback['Lat'] = t_df['LATITUDE']
                res_fallback['Lon'] = t_df['LONGITUDE']
                res_fallback['Freq'] = t_df['FREKANS']
                res_fallback['ServiceTime'] = t_df['ParsedServiceTime']
                
                optimized = res_fallback

            if not optimized.empty: all_results.append(optimized)
            
        if not all_results: 
            print("DEBUG: No territories optimized. Returning original.")
            original_df_full = load_with_engine(input_file)
            original_df_full.to_excel(output_file, index=False)
            return True
        
        final_updates = pd.concat(all_results, ignore_index=True)
        print(f"DEBUG: Optimization finished in {time.time()-t0:.2f}s")
        
        if len(final_updates) != len(df):
             # Expected mismatch if expanding rows (High Freq)
             pass 

        print("DEBUG: Reloading for update (Expansion Mode)...")
        original_df_full = load_with_engine(input_file)
        
        # 1. Identify rows that were optimized (by Index)
        # Note: final_updates['Index'] contains duplicates for high freq
        optimized_indices = final_updates['Index'].unique()
        
        # 2. Get metadata from original for these rows
        # We need columns that are NOT in final_updates or need to be preserved (like Name, Address)
        # final_updates has: Index, Cluster, Day, Lat, Lon, Freq, ServiceTime, Week
        
        # Cols to exclude from hydrate (because we use calculated ones)
        calc_cols = ['Day', 'Week', 'Cluster', 'Index', 'Lat', 'Lon', 'Freq', 'ServiceTime']
        meta_cols = [c for c in original_df_full.columns if c not in ['DAY', 'WEEK', 'TERRITORY ID', 'LATITUDE', 'LONGITUDE', 'FREKANS', 'SERVICE TIME']] 
        # Actually we want ALL cols except the ones we are replacing.
        # But we need basic ones like Territory ID.
        
        # Simpler approach: 
        # Left Join final_updates with original_df_full on 'Index'
        # But we need to handle column name collisions.
        
        # Prepare metadata dataframe (indexed by Index)
        # Ensure we keep the original Index
        df_meta = original_df_full.loc[optimized_indices].copy()
        
        # 3. Merge
        # final_updates has correct Day, Week. 
        # But final_updates has multiple rows per Index (Split Days).
        # We need to AGGREGATE them into a single row before hydration if "Single ID" is required.
        
        # Helper map
        day_map_rev = {
            '1-PAZARTESI': 'M', '2-SALI': 'T', '3-ÇARŞAMBA': 'W', 
            '4-PERŞEMBE': 'R', '5-CUMA': 'F', '6-CUMARTESI': 'U',
            '7-PAZAR': 'S'
        }
        # Inverted map for standardizing if needed, or just use values directly if they are already standard.
        # Our engine produces '1-PAZARTESI' etc. or standard allowed_days.
        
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
                # If unique weeks exist, join them or keep distinct
                unique_weeks = sorted(list(set(x['Week'].astype(str))))
                if len(unique_weeks) == 1:
                    w_str = unique_weeks[0]
                else:
                    # Logic for merging weeks? 
                    # If any contains '1234', use '1234'
                    # Else join? 
                    # For High Freq, usually we want 1234.
                    # For Low Freq, it should be single.
                    if any('1234' in w for w in unique_weeks):
                        w_str = "1234"
                    else:
                         w_str = ",".join(unique_weeks)

                # Return first values for static cols, agg for others
                res = x.iloc[0].copy()
                res['Day'] = day_code
                res['Week'] = w_str
                return res
            except Exception as e:
                # Fallback
                return x.iloc[0]

        # Aggregate final_updates by Index
        final_updates_agg = final_updates.groupby('Index').apply(agg_row).reset_index(drop=True)
        final_updates = final_updates_agg # Replace with aggregated version

        # Rename original cols to avoid conflict if needed, or drop them
        if 'DAY' in df_meta.columns: df_meta = df_meta.drop(columns=['DAY'])
        if 'WEEK' in df_meta.columns: df_meta = df_meta.drop(columns=['WEEK'])
        
        # Perform Merge: final_updates LEFT JOIN df_meta
        # final_updates 'Index' matches df_meta.index
        df_hydrated = pd.merge(final_updates, df_meta, left_on='Index', right_index=True, how='left')
        
        # Map columns back to standard names
        df_hydrated['DAY'] = df_hydrated['Day']
        df_hydrated['WEEK'] = df_hydrated['Week']
        # Ensure Territory ID is present (it might be in df_meta)
        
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
