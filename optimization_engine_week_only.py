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

# --- WEEK ONLY STRATEGY ---
# Simplest possible engine: Keeps Day, Clusters Weeks.

def optimize_territory(territory_id, territory_df, allowed_days=None, depot_coords=None):
    if allowed_days is None: allowed_days = WORKING_DAYS
    
    # 1. Prepare Result DataFrame from Input
    # We must respect existing DAY.
    
    # Standardize 'DAY' column
    if 'DAY' not in territory_df.columns:
        # Fallback: If no day, we cannot be "Week Only". 
        # But maybe we can assume M if missing?
        # Let's error or warn.
        print("WARNING: Week Only strategy requires existing 'DAY' column. Defaulting to 'M'.")
        territory_df['Day'] = 'M'
    else:
        # Map existing days to codes
        def clean_day(d):
            d_str = str(d).strip().upper()
            if 'PAZARTESI' in d_str or 'MONDAY' in d_str: return 'M'
            if 'SALI' in d_str or 'TUESDAY' in d_str: return 'T'
            if 'ÇARŞAMBA' in d_str or 'WEDNESDAY' in d_str: return 'W'
            if 'PERŞEMBE' in d_str or 'THURSDAY' in d_str: return 'R'
            if 'CUMA' in d_str or 'FRIDAY' in d_str: return 'F'
            if 'CUMARTESI' in d_str or 'SATURDAY' in d_str: return 'U'
            if 'PAZAR' in d_str or 'SUNDAY' in d_str: return 'S'
            
            # Code handling
            if d_str in ['M', 'T', 'W', 'R', 'F', 'U', 'S']: return d_str
            # Legacy 1-Pazartesi
            if '1' in d_str and '-' in d_str: return 'M'
            if '2' in d_str: return 'T'
            if '3' in d_str: return 'W'
            if '4' in d_str: return 'R'
            if '5' in d_str: return 'F'
            if '6' in d_str: return 'U'
            return 'M' # Fallback
            
        territory_df['Day'] = territory_df['DAY'].apply(clean_day)

    # Create Result Structure
    res_df = territory_df.copy()
    res_df['Index'] = territory_df.index
    res_df['Freq'] = territory_df['FREKANS']
    res_df['ServiceTime'] = territory_df['ParsedServiceTime']
    res_df['Lat'] = territory_df['LATITUDE']
    res_df['Lon'] = territory_df['LONGITUDE']
    res_df['Cluster'] = 0 # Dummy
    res_df['Week'] = 1234 # Extracted later
    
    # Filter columns to return
    res_df = res_df[['Index', 'Cluster', 'Day', 'Lat', 'Lon', 'Freq', 'ServiceTime', 'Week']]

    # --- WEEKLY LOGIC (BALANCED SPATIAL SPLIT) ---
    # Copied from V9
    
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
                
        # 3. Balance Freq 1 Weeks
        # Zone A currently has Week 1. We need to split into Week 3.
        # Zone B currently has Week 2. We need to split into Week 4.
        
        # Split Zone A (1 -> 1, 3)
        if f1_group_a:
            w1, w3 = perform_balanced_split(f1_group_a, res_df)
            res_df.loc[w3, 'Week'] = 3
            
        # Split Zone B (2 -> 2, 4)
        if f1_group_b:
            w2, w4 = perform_balanced_split(f1_group_b, res_df)
            res_df.loc[w4, 'Week'] = 4
            
    return res_df

def run_optimization(input_file, output_file, territory_col='TERRITORY ID', allowed_days=None):
    t0 = time.time()
    df = load_and_preprocess_data(input_file)
    
    unique_territories = df[territory_col].unique()
    all_results = []
    
    for tid in unique_territories:
        t_df = df[df[territory_col] == tid].copy()
        
        # Try to parse depot if available in data? No, use global default
        depot = DEPOT_COORDS
        
        # Run Week Only Optimization
        res_df = optimize_territory(tid, t_df, allowed_days=allowed_days, depot_coords=depot)
        if not res_df.empty:
            all_results.append(res_df)
            
    if all_results:
        final_updates = pd.concat(all_results, ignore_index=True)
        # Hydration logic (Simplified compared to V9 as Day didn't change much)
        # But we need to return full format
        
        original_df_full = load_with_engine(input_file)
        
        # 1. Map result back to original DF
        # Identify rows by Index
        # Update Week and Day (Day shouldn't change, but good to ensure format)
        
        # Map: Index -> Week
        idx_to_week = final_updates.set_index('Index')['Week'].to_dict()
        idx_to_day = final_updates.set_index('Index')['Day'].to_dict()
        
        # Apply
        # Convert week codes to string if needed
        def get_week(idx):
            return idx_to_week.get(idx, 1234) # Default 1234
        
        original_df_full['WEEK'] = original_df_full.index.map(get_week)
        
        # Day Map (Convert code to long name if needed, or keep short?)
        # User app likely expects code or existing format.
        # Let's keep original DAY if Week Only, but we standardized it.
        # If we update DAY column, we might break format '1-PAZARTESI'.
        # Since logic said "Don't change days", we should NOT touch the DAY column unless necessary.
        # But 'optimize_territory' standardizes it.
        # Week Only implies DAY is static. So let's NOT update the DAY column in output to be safe?
        # User said: "Week Only Strategy rutların günlerine hiç dokunmayacaksın." (Don't touch days)
        # So we only update WEEK.
        
        original_df_full.to_excel(output_file, index=False)
        return True
    
    return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python optimization_engine_week_only.py <input_xlsx> <output_xlsx>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    success = run_optimization(input_file, output_file)
    if success:
        print("Optimization (Week Only) complete.")
    else:
        print("Optimization failed.")
