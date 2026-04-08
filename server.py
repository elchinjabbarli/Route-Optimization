import pandas as pd
from flask import Flask, request, send_file, render_template, send_from_directory, jsonify
import os
import optimization_engine_v7
import optimization_engine_v8
import optimization_engine_v9

app = Flask(__name__, static_folder='.', template_folder='.')

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return send_file('route_viz.html')

@app.route('/get_depots')
def get_depots():
    try:
        print("Loading DEPOT DATA.xls...")
        df = pd.read_excel('DEPOT DATA.xls')
        # Standardize columns: upper and strip
        df.columns = [str(c).upper().strip() for c in df.columns]
        print(f"Columns found: {df.columns.tolist()}")
        
        depots = []
        for _, row in df.iterrows():
            # Robust ID fetch
            did = row.get('DEPOT ID')
            if pd.isna(did): continue
            
            # Robust Name fetch
            name = row.get('DEPOT NAME')
            if pd.isna(name): name = row.get('DEPO ADI') # Fallback Turkish
            if pd.isna(name): name = f"Depot {did}"
            
            # Robust Coords
            lat = row.get('LATITUDE')
            lon = row.get('LONGITUDE')
            
            depots.append({
                'id': did,
                'name': name,
                'lat': lat,
                'lon': lon
            })
        print(f"Loaded {len(depots)} depots.")
        return jsonify(depots)
    except Exception as e:
        print(f"Error reading depots: {e}")
        import traceback
        traceback.print_exc()
        return jsonify([]), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
        
    if file:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        
        # Get selected territories (JSON string list)
        import json
        selected_territories = None
        territory_config = None 
        
        if 'territories' in request.form:
             try:
                 parsed = json.loads(request.form['territories'])
                 # Check if it's the new complex format { 'territories': [], 'config': {} }
                 # But previous code expected a list.
                 # Let's support both or expect the new format.
                 # Actually, route_viz sends 'territories' as list. 
                 # We should look for a NEW field 'territory_config'
                 selected_territories = parsed
                 if not isinstance(selected_territories, list):
                     selected_territories = None
             except:
                 selected_territories = None 
        
        if 'territory_config' in request.form:
            try:
                territory_config = json.loads(request.form['territory_config'])
            except:
                territory_config = {}

        base_name = os.path.splitext(file.filename)[0]
        
        # Run V7
        out_v7 = f"Optimized_V7_{base_name}.xlsx"
        path_v7 = os.path.join(OUTPUT_FOLDER, out_v7)
        try:
            optimization_engine_v7.run_optimization(filepath, path_v7, selected_territories, territory_config)
        except Exception as e:
            print(f"V7 Error: {e}")
            import traceback
            traceback.print_exc()
            
        # Run V8
        out_v8 = f"Optimized_V8_{base_name}.xlsx"
        path_v8 = os.path.join(OUTPUT_FOLDER, out_v8)
        try:
            optimization_engine_v8.run_optimization(filepath, path_v8, selected_territories, territory_config)
        except Exception as e:
             print(f"V8 Error: {e}")
             import traceback
             traceback.print_exc()

        # Run V9
        out_v9 = f"Optimized_V9_{base_name}.xlsx"
        path_v9 = os.path.join(OUTPUT_FOLDER, out_v9)
        try:
            optimization_engine_v9.run_optimization(filepath, path_v9, selected_territories, territory_config)
        except Exception as e:
             print(f"V9 Error: {e}")
             import traceback
             traceback.print_exc()

        return {
            'v7_url': f'/download/{out_v7}',
            'v8_url': f'/download/{out_v8}',
            'v9_url': f'/download/{out_v9}'
        }, 200

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
