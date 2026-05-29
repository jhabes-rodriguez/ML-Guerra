"""Descarga incremental de datos faltantes de GDELT con esperas largas."""
import urllib.request, urllib.parse, json, csv, ssl, time
import pandas as pd

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

# Cargar datos existentes
edf = pd.read_csv('data/gdelt_historical.csv')
existing = {}
for _, row in edf.iterrows():
    existing[row['date']] = dict(row)

def gdelt(query, mode):
    params = urllib.parse.urlencode({
        'query': query, 'mode': mode, 'format': 'json',
        'STARTDATETIME': '20251020000000', 'ENDDATETIME': '20260510000000'
    })
    url = 'https://api.gdeltproject.org/api/v2/doc/doc?' + params
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    resp = urllib.request.urlopen(req, context=ctx, timeout=60)
    return json.loads(resp.read().decode('utf-8'))

queries = [
    ('iran israel', 'timelinevol', 'gdelt_vol_iran_israel'),
    ('iran israel', 'timelinetone', 'gdelt_tone_iran_israel'),
    ('hormuz houthi red sea', 'timelinetone', 'gdelt_tone_maritime'),
]

for q, m, col in queries:
    # Skip if already have this column
    if any(col in v for v in existing.values()):
        print(f'Skipping {col} (ya existe)')
        continue
    
    print(f'Esperando 15s antes de consultar {col}...')
    time.sleep(15)
    
    try:
        r = gdelt(q, m)
        if r and 'timeline' in r:
            for s in r['timeline']:
                for p in s.get('data', []):
                    d = p.get('date', '')
                    if len(d) >= 8:
                        dk = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
                        existing.setdefault(dk, {'date': dk})[col] = p.get('value', 0)
        print(f'  OK: {col}')
    except Exception as e:
        print(f'  Error: {e}')

# Guardar
rows = [v for k, v in sorted(existing.items())]
keys = sorted(set().union(*[r.keys() for r in rows]))
with open('data/gdelt_historical.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f'Guardado: {len(rows)} filas, columnas: {keys}')
