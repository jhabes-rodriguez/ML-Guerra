import streamlit as st
import pandas as pd
import json
import joblib
import os
import folium
from streamlit_folium import st_folium
import plotly.express as px

# Configuración de la página
st.set_page_config(
    page_title="Inteligencia Multifuente",
    page_icon="🌍",
    layout="wide"
)

# Estilos CSS personalizados para que se vea más profesional (Aesthetics)
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stMetric {
        background-color: #1E232E;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #3A3F4B;
    }
    .stAlert {
        border-radius: 10px;
    }
    h1, h2, h3 {
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }
    .highlight {
        color: #EF4444;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# Funciones de carga de datos
# =============================================================================
@st.cache_data
def load_dataset():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'integrated_dataset.csv')
    if os.path.exists(path):
        df = pd.read_csv(path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    return None

@st.cache_data
def load_model_results():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model_results.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

@st.cache_resource
def load_ml_components():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
    features_path = os.path.join(base_dir, 'models', 'feature_cols.pkl')
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        features = joblib.load(features_path)
        return model, scaler, features
    return None, None, None

# =============================================================================
# Interfaz principal
# =============================================================================

st.title("🌍 Sistema de Inteligencia Multifuente: Escalada Regional")
st.markdown("""
**Proyecto Final Machine Learning 1 — Universidad Externado de Colombia**  
Este dashboard integra fuentes OSINT (UKMTO, GDELT, RSS, OpenSky) para analizar y predecir incidentes de seguridad marítima en la región del Medio Oriente.
""")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Explorador de Datos (EDA)", "🤖 Modelo Predictivo", "🗺️ Mapa Táctico", "ℹ️ Metodología y Límites"])

df = load_dataset()
results = load_model_results()
model, scaler, feature_cols = load_ml_components()

# -----------------------------------------------------------------------------
# TAB 1: EDA
# -----------------------------------------------------------------------------
with tab1:
    st.header("Análisis Exploratorio de Datos (EDA)")
    
    if df is not None:
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Días Analizados", len(df))
        col2.metric("Días con Incidentes", int(df['target_incident'].sum()))
        col3.metric("Tasa de Incidentes", f"{(df['target_incident'].sum() / len(df) * 100):.1f}%")
        col4.metric("Fuentes Integradas", 4)
        
        st.divider()
        
        # Filtros de fecha
        st.subheader("Filtros Temporales")
        min_d = df['date'].min().date()
        max_d = df['date'].min().date()
        # Ensure we don't crash if df is empty
        if not pd.isna(df['date'].max()):
             max_d = df['date'].max().date()
             
        start_date, end_date = st.slider(
            "Seleccione rango de fechas",
            min_value=min_d,
            max_value=max_d,
            value=(min_d, max_d)
        )
        
        mask = (df['date'].dt.date >= start_date) & (df['date'].dt.date <= end_date)
        filtered_df = df[mask]
        
        col_plot1, col_plot2 = st.columns(2)
        
        with col_plot1:
            # Gráfico de incidentes y tendencias
            fig1 = px.line(filtered_df, x='date', y=['prev_day_incidents', 'rolling_7d_incidents'], 
                          title='Tendencia de Incidentes Marítimos (UKMTO)',
                          labels={'value': 'Cantidad', 'variable': 'Métrica'})
            # Añadir marcas donde hubo incidentes reales (target)
            incidentes = filtered_df[filtered_df['target_incident'] == 1]
            fig1.add_scatter(x=incidentes['date'], y=incidentes['target_incident'], mode='markers', 
                            marker=dict(color='red', size=8), name='Día con Incidente')
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_plot2:
            # Gráfico de GDELT
            fig2 = px.line(filtered_df, x='date', y='gdelt_vol_conflict_attack',
                          title='Volumen Mediático de Conflictos (GDELT)',
                          color_discrete_sequence=['#F59E0B'])
            st.plotly_chart(fig2, use_container_width=True)
            
        st.markdown("### Datos Crudos")
        st.dataframe(filtered_df.tail(10), use_container_width=True)
    else:
        st.error("No se pudo cargar el dataset integrado.")

# -----------------------------------------------------------------------------
# TAB 2: Modelo Predictivo
# -----------------------------------------------------------------------------
with tab2:
    st.header("Resultados de Machine Learning")
    
    if results is not None:
        best_name = results['best_model']
        best_metrics = results['results'][best_name]
        
        st.success(f"**Mejor Modelo:** {best_name}")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("F1-Score (Test)", f"{best_metrics['f1']:.4f}")
        col2.metric("F1-Score (CV Walk-Forward)", f"{best_metrics['cv_f1_mean']:.4f}")
        col3.metric("Precision", f"{best_metrics['precision']:.4f}")
        col4.metric("Recall", f"{best_metrics['recall']:.4f}")
        
        st.info("💡 **Nota Metodológica:** La evaluación utiliza *Walk-Forward Cross-Validation* y un split estrictamente temporal (75/25) para simular el comportamiento real de predicción hacia el futuro, evitando fugas de datos.")
    
    if model is not None and feature_cols is not None:
        st.subheader("Simulador Predictivo")
        st.markdown("Modifica las variables para ver cómo afecta la predicción de un incidente.")
        
        col_sim1, col_sim2 = st.columns(2)
        
        input_data = {}
        for col in feature_cols:
            input_data[col] = 0.0 # Default
            
        with col_sim1:
            input_data['prev_day_incidents'] = st.number_input("Incidentes el día anterior", min_value=0, max_value=10, value=1)
            input_data['rolling_7d_incidents'] = st.number_input("Promedio incidentes últimos 7 días", min_value=0.0, max_value=10.0, value=0.5)
            input_data['gdelt_vol_conflict_attack'] = st.slider("Volumen GDELT (Ataques)", 0.0, 5.0, 0.1)
            
        with col_sim2:
            input_data['prev_cat_Attack'] = st.checkbox("¿Hubo un ataque ayer?")
            input_data['day_of_week'] = st.selectbox("Día de la semana", options=[0,1,2,3,4,5,6], format_func=lambda x: ["Lunes","Martes","Miércoles","Jueves","Viernes","Sábado","Domingo"][x])
            
        # Convert bools
        input_data['prev_cat_Attack'] = 1.0 if input_data['prev_cat_Attack'] else 0.0
            
        # Predicción usando el umbral optimizado
        input_df = pd.DataFrame([input_data])
        input_scaled = scaler.transform(input_df)
        prob = model.predict_proba(input_scaled)[0][1]
        
        # Recuperar el mejor umbral desde los resultados
        best_name = results['best_model']
        thresh = results.get('best_threshold', 0.5)
        
        pred = 1 if prob >= thresh else 0
        
        st.divider()
        st.subheader("Resultado de Predicción")
        
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            if pred == 1:
                st.error("🚨 **RIESGO ALTO**")
            else:
                st.success("✅ **RIESGO BAJO**")
        with res_col2:
            st.progress(float(prob))
            st.write(f"Probabilidad de incidente marítimo hoy: **{prob*100:.1f}%**")

# -----------------------------------------------------------------------------
# TAB 3: Mapa Táctico
# -----------------------------------------------------------------------------
with tab3:
    st.header("Visualización de Movilidad (OpenSky)")
    st.markdown("Capa de vuelos en la región del Medio Oriente.")
    
    map_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'mapa_aviones_conflicto.html')
    
    if os.path.exists(map_path):
        with open(map_path, 'r', encoding='utf-8') as f:
            html_data = f.read()
        st.components.v1.html(html_data, height=600)
    else:
        st.warning("El mapa táctico de aviones no ha sido generado. Ejecuta `generar_mapa_aviones.py`.")

# -----------------------------------------------------------------------------
# TAB 4: Metodología
# -----------------------------------------------------------------------------
with tab4:
    st.header("Metodología y Limitaciones")
    
    st.markdown("""
    ### Pregunta Analítica
    > ¿Es posible predecir la ocurrencia de incidentes marítimos en zonas de conflicto a partir de señales combinadas de movilidad aérea, cobertura mediática e historial de incidentes?
    
    ### Fuentes Utilizadas
    1. **UKMTO**: Reportes oficiales de seguridad marítima (Target y variables rezagadas).
    2. **GDELT**: Proyecto global de monitoreo de medios (Volumen de noticias sobre ataques).
    3. **RSS Feeds**: Al Jazeera, BBC, Google News (Tono y menciones).
    4. **OpenSky Network**: Movilidad aérea (Densidad de tráfico).
    
    ### Limitaciones Reconocidas
    * **Descarte de OpenSky**: Se eliminaron los datos de aviación del modelo predictivo porque resultaron ser ruido estadístico (un solo snapshot válido en 203 días).
    * **Falsas Alarmas (Trade-off de Seguridad)**: El modelo final (Naive Bayes) se optimizó con un umbral sensible (0.35) para asegurar detectar todos los incidentes (Recall 1.0). Esto provoca múltiples alarmas falsas, una decisión consciente para priorizar la seguridad.
    * **Datos Muestrales**: Las fuentes OSINT gratuitas tienen sesgos y lags. Este ejercicio prueba el pipeline, no garantiza un despliegue militar en tiempo real.
    """)
