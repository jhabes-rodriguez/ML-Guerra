"""
Adquisicion de datos historicos de GDELT y NASA FIRMS.
Fuentes oficiales del enunciado ML1.
"""
import urllib.request
import urllib.parse
import json
import csv
import ssl
import os
import time
from datetime import datetime

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

def fetch_url(url, timeout=30):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    response = urllib.request.urlopen(req, context=ctx, timeout=timeout)
    return response.read().decode('utf-8')

# =============================================================================
#  GDELT
# =============================================================================

def fetch_gdelt_timeline(query, start_date, end_date, mode="timelinevol"):
    start_str = start_date.strftime("%Y%m%d%H%M%S")
    end_str = end_date.strftime("%Y%m%d%H%M%S")
    
    # URL-encode the query properly
    params = urllib.parse.urlencode({
        'query': query,
        'mode': mode,
        'format': 'json',
        'STARTDATETIME': start_str,
        'ENDDATETIME': end_str
    })
    
    url = f"https://api.gdeltproject.org/api/v2/doc/doc?{params}"
    print(f"  GDELT ({mode}): {query[:50]}...")
    
    try:
        data = fetch_url(url)
        result = json.loads(data)
        return result
    except Exception as e:
        print(f"    Error: {e}")
        return None

def process_gdelt_data(start_date, end_date):
    queries = {
        'iran_israel': 'iran israel',
        'conflict_attack': 'attack strike missile iran israel',
        'maritime_security': 'hormuz houthi red sea attack',
    }
    
    all_data = {}
    
    for label, query in queries.items():
        # Volumen
        vol_data = fetch_gdelt_timeline(query, start_date, end_date, "timelinevol")
        if vol_data and 'timeline' in vol_data:
            for series in vol_data['timeline']:
                for point in series.get('data', []):
                    date_str = point.get('date', '')
                    if len(date_str) >= 8:
                        date_key = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                        if date_key not in all_data:
                            all_data[date_key] = {}
                        all_data[date_key][f'gdelt_vol_{label}'] = point.get('value', 0)
        
        time.sleep(3)
        
        # Tono
        tone_data = fetch_gdelt_timeline(query, start_date, end_date, "timelinetone")
        if tone_data and 'timeline' in tone_data:
            for series in tone_data['timeline']:
                for point in series.get('data', []):
                    date_str = point.get('date', '')
                    if len(date_str) >= 8:
                        date_key = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                        if date_key not in all_data:
                            all_data[date_key] = {}
                        all_data[date_key][f'gdelt_tone_{label}'] = point.get('value', 0)
        
        time.sleep(3)
    
    rows = []
    for date_key, metrics in sorted(all_data.items()):
        row = {'date': date_key}
        row.update(metrics)
        rows.append(row)
    
    return rows

# =============================================================================
#  NASA FIRMS
# =============================================================================

def fetch_nasa_firms():
    """
    Descarga hotspots termicos de NASA FIRMS usando el endpoint abierto.
    Zona: Oriente Medio (bbox: west=30, south=12, east=65, north=40)
    """
    print("\n  Consultando NASA FIRMS (area endpoint)...")
    
    # Endpoint abierto de FIRMS para area con bounding box
    # west,south,east,north
    bbox = "30,12,65,40"
    
    # Intentar con VIIRS_SNPP_SP (standard product) y diferentes periodos
    datasets = ['VIIRS_SNPP_SP', 'VIIRS_NOAA20_NRT', 'MODIS_NRT']
    days_options = [10, 7, 3, 2, 1]
    
    all_fires = []
    
    for dataset in datasets:
        for days in days_options:
            url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/DEMO_KEY/{dataset}/{bbox}/{days}"
            print(f"  Probando {dataset} ({days} dias)...")
            try:
                data = fetch_url(url, timeout=60)
                if data.startswith('<!') or 'error' in data.lower()[:100]:
                    print(f"    -> Respuesta no valida")
                    continue
                    
                lines = data.strip().split('\n')
                if len(lines) > 1:
                    reader = csv.DictReader(lines)
                    for row in reader:
                        all_fires.append({
                            'date': row.get('acq_date', ''),
                            'latitude': row.get('latitude', ''),
                            'longitude': row.get('longitude', ''),
                            'brightness': row.get('bright_ti4', row.get('brightness', '')),
                            'confidence': row.get('confidence', ''),
                            'frp': row.get('frp', ''),
                            'country_id': row.get('country_id', '')
                        })
                    print(f"    -> {len(lines)-1} hotspots descargados")
                    # Si funciono, no necesitamos probar mas
                    if all_fires:
                        return all_fires
                else:
                    print(f"    -> Sin datos")
            except Exception as e:
                print(f"    -> Error: {e}")
            time.sleep(1)
    
    return all_fires

# =============================================================================
#  MAIN
# =============================================================================

def main():
    os.makedirs('data', exist_ok=True)
    
    start_date = datetime(2025, 10, 20)
    end_date = datetime(2026, 5, 10)
    
    print("="*60)
    print("  ADQUISICION DE DATOS HISTORICOS")
    print(f"  Periodo: {start_date.date()} a {end_date.date()}")
    print("="*60)
    
    # --- GDELT ---
    print("\n[1/2] GDELT - Narrativa mediatica historica")
    print("-"*50)
    gdelt_rows = process_gdelt_data(start_date, end_date)
    
    if gdelt_rows:
        gdelt_path = 'data/gdelt_historical.csv'
        keys = set()
        for row in gdelt_rows:
            keys.update(row.keys())
        keys = sorted(keys)
        
        with open(gdelt_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(gdelt_rows)
        print(f"\n  GDELT guardado: {len(gdelt_rows)} dias de datos")
        print(f"  Columnas: {keys}")
    else:
        print("\n  No se obtuvieron datos de GDELT")
    
    # --- NASA FIRMS ---
    print("\n[2/2] NASA FIRMS - Hotspots termicos")
    print("-"*50)
    firms_rows = fetch_nasa_firms()
    
    if firms_rows:
        firms_path = 'data/nasa_firms.csv'
        keys = sorted(firms_rows[0].keys())
        with open(firms_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(firms_rows)
        print(f"\n  FIRMS guardado: {len(firms_rows)} hotspots")
    else:
        print("\n  No se obtuvieron datos de NASA FIRMS (requiere API key real)")
        print("  Se puede registrar gratis en: https://firms.modaps.eosdis.nasa.gov/api/")
    
    print("\n" + "="*60)
    print("  ADQUISICION COMPLETADA")
    print("="*60)

if __name__ == '__main__':
    main()
