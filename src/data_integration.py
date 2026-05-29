"""
Integracion de todas las fuentes en un dataset unificado.
Fuentes: UKMTO (target), GDELT (noticias historicas), OpenSky (movilidad), RSS (noticias recientes).
"""
import pandas as pd
import numpy as np
import os

def load_ukmto(filepath):
    """Carga UKMTO y crea target + features lagged."""
    print(f"Cargando UKMTO desde {filepath}...")
    if not os.path.exists(filepath):
        return pd.DataFrame()
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['fecha']).dt.date
    
    # Crear dummies de categoria
    if 'categoria' in df.columns:
        cat_dummies = pd.get_dummies(df['categoria'], prefix='cat')
        df = pd.concat([df, cat_dummies], axis=1)
        cat_cols = [c for c in df.columns if c.startswith('cat_')]
        
        agg_dict = {c: 'sum' for c in cat_cols}
        agg_dict['fecha'] = 'count'
        agg = df.groupby('date').agg(agg_dict).rename(columns={'fecha': '_count'})
        return agg.reset_index()
    else:
        agg = df.groupby('date').size().reset_index(name='_count')
        return agg

def load_gdelt(filepath):
    """Carga datos historicos de GDELT (volumen y tono de noticias por dia)."""
    print(f"Cargando GDELT desde {filepath}...")
    if not os.path.exists(filepath):
        return pd.DataFrame()
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date']).dt.date
    return df

def load_news_rss(filepath):
    """Carga noticias RSS como features complementarios."""
    print(f"Cargando RSS desde {filepath}...")
    if not os.path.exists(filepath):
        return pd.DataFrame()
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date_only']).dt.date
    df['text'] = df['title'].fillna('') + ' ' + df['description'].fillna('')
    df['text'] = df['text'].str.lower()
    
    df['mentions_iran'] = df['text'].str.contains(r'iran', regex=False).astype(int)
    df['mentions_israel'] = df['text'].str.contains(r'israel', regex=False).astype(int)
    df['mentions_attack'] = df['text'].str.contains(r'attack|strike|missile|drone', regex=True).astype(int)
    
    agg = df.groupby('date').agg({
        'title': 'count',
        'mentions_iran': 'sum',
        'mentions_israel': 'sum',
        'mentions_attack': 'sum'
    }).rename(columns={'title': 'rss_news_count'})
    
    return agg.reset_index()

def load_planes(filepath):
    """Carga datos de OpenSky."""
    print(f"Cargando OpenSky desde {filepath}...")
    if not os.path.exists(filepath):
        return pd.DataFrame()
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['tiempo_posicion'], unit='s').dt.date
    
    agg = df.groupby('date').agg(
        planes_detected=('icao24', 'nunique'),
        num_countries=('pais_origen', 'nunique'),
    ).reset_index()
    return agg

def main():
    # Cargar todas las fuentes
    ukmto_df = load_ukmto('ukmto_dataset_vectorizado.csv')
    gdelt_df = load_gdelt('data/gdelt_historical.csv')
    rss_df = load_news_rss('data/news_dataset.csv')
    planes_df = load_planes('datos_aviones.csv')
    
    print(f"\nDias con datos:")
    for name, df in [('UKMTO', ukmto_df), ('GDELT', gdelt_df), ('RSS', rss_df), ('OpenSky', planes_df)]:
        if not df.empty:
            print(f"  {name}: {len(df)} dias")
        else:
            print(f"  {name}: sin datos")
    
    # Rango de fechas
    dfs = [df for df in [ukmto_df, gdelt_df, rss_df, planes_df] if not df.empty]
    min_date = min(df['date'].min() for df in dfs)
    max_date = max(df['date'].max() for df in dfs)
    
    all_dates = pd.DataFrame({'date': pd.date_range(min_date, max_date).date})
    
    # Merge en orden: primero UKMTO (tiene el target)
    merged = pd.merge(all_dates, ukmto_df, on='date', how='left')
    merged = pd.merge(merged, gdelt_df, on='date', how='left')
    merged = pd.merge(merged, rss_df, on='date', how='left')
    merged = pd.merge(merged, planes_df, on='date', how='left')
    
    # Target (si _count > 0)
    merged['_count'] = merged['_count'].fillna(0)
    merged['target_incident'] = (merged['_count'] > 0).astype(int)
    
    # Lag de 1 dia para evitar leakage (AHORA SOBRE LA LINEA DE TIEMPO CONTINUA)
    cat_cols = [c for c in merged.columns if c.startswith('cat_')]
    for c in cat_cols:
        merged[c] = merged[c].fillna(0)
        merged[f'prev_{c}'] = merged[c].shift(1).fillna(0)
    
    merged['prev_day_incidents'] = merged['_count'].shift(1).fillna(0)
    merged['rolling_3d_incidents'] = merged['_count'].shift(1).rolling(3, min_periods=1).mean().fillna(0)
    merged['rolling_7d_incidents'] = merged['_count'].shift(1).rolling(7, min_periods=1).mean().fillna(0)
    
    # Eliminar columnas de UKMTO del mismo dia para que no filtren info
    merged = merged.drop(columns=cat_cols + ['_count'])
    
    # Rellenar features con 0 (ausencia de datos = sin actividad)
    fill_cols = [c for c in merged.columns if c not in ['date', 'target_incident']]
    for col in fill_cols:
        merged[col] = merged[col].fillna(0)
    
    # Features temporales
    merged['date_dt'] = pd.to_datetime(merged['date'])
    merged['day_of_week'] = merged['date_dt'].dt.dayofweek
    merged['is_weekend'] = (merged['day_of_week'] >= 5).astype(int)
    merged = merged.drop(columns=['date_dt'])
    
    # Guardar
    output_path = 'data/integrated_dataset.csv'
    merged.to_csv(output_path, index=False)
    
    print(f"\nDataset integrado: {output_path}")
    print(f"  Filas: {len(merged)}")
    print(f"  Columnas ({len(merged.columns)}): {list(merged.columns)}")
    print(f"\nTarget: {merged['target_incident'].value_counts().to_dict()}")
    
    # Verificar varianza
    print(f"\nVarianza de features:")
    numeric = merged.select_dtypes(include=[np.number]).columns
    for col in numeric:
        v = merged[col].var()
        flag = " ** SIN VARIANZA **" if v == 0 else ""
        print(f"  {col}: {v:.4f}{flag}")

if __name__ == '__main__':
    main()
