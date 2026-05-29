# Sistema de Inteligencia Multifuente — Conflicto Irán-Israel-EE.UU.

**Proyecto Final — Machine Learning 1 (ML1-2026I)**  
Universidad Externado de Colombia — Pregrado en Ciencia de Datos

---

## Pregunta Analítica

> ¿Es posible predecir la ocurrencia de incidentes marítimos en zonas de conflicto (Estrecho de Ormuz, Mar Rojo, Golfo de Adén) a partir de señales combinadas de movilidad aérea, cobertura mediática y patrones temporales de escalada?

## Unidad de Análisis

**Ventana temporal de 1 día (país-día).** Cada fila del dataset integrado representa un día calendario con métricas agregadas de todas las fuentes. Se eligió esta granularidad porque:
- Los incidentes UKMTO se reportan con resolución diaria.
- Los feeds RSS publican noticias con frecuencia diaria.
- Ventanas más cortas (6h, 12h) generarían demasiados valores nulos.

## Variable Objetivo (Target)

`target_incident`: Variable binaria que indica si ocurrió al menos un incidente marítimo reportado por UKMTO en ese día (1 = sí, 0 = no).

## Fuentes de Datos

| Fuente | Tipo | Acceso | Qué aporta |
|--------|------|--------|------------|
| **UKMTO** | Eventos/conflicto estructurado | Web scraping | Target + features temporales de incidentes previos |
| **GDELT** | Noticias globales históricas | API pública | Tono mediático, volumen de cobertura Irán-Israel, conflicto y marítimo |
| **Al Jazeera RSS** | Texto noticioso | RSS feed | Cobertura mediática regional, menciones de actores |
| **BBC Middle East RSS** | Texto noticioso | RSS feed | Contraste editorial occidental |
| **Google News RSS** | Agregación de noticias | RSS feed | Diversidad de medios y volumen informativo |
| **OpenSky Network** | Movilidad aérea | API REST pública | Descartada por insuficiencia de datos (ver Limitaciones) |

### Decisiones sobre fuentes

- **Por qué UKMTO:** Es la fuente oficial de incidentes marítimos en la región. Provee eventos verificados con fecha y descripción textual, ideales para construir el target.
- **Por qué GDELT:** Provee datos históricos de cobertura mediática global con resolución diaria, incluyendo tono y volumen por tema. Complementa los feeds RSS que solo capturan noticias recientes.
- **Por qué RSS además de GDELT:** Los feeds RSS proveen texto completo y permiten extraer menciones específicas de actores (Irán, Israel) y vocabulario bélico que GDELT no desagrega de esa forma.
- **Por qué se descartó OpenSky del modelo final:** Si bien se recolectaron datos de movilidad aérea vía la API de OpenSky Network, la fuente solo provee snapshots instantáneos, no series históricas. El resultado fue un único día con datos reales y 202 días con ceros, lo cual constituye ruido puro. Los features `planes_detected` y `num_countries` fueron eliminados del pipeline de modelado.

## Features del Modelo (17 features finales)

| Feature | Fuente | Descripción |
|---------|--------|-------------|
| `prev_day_incidents` | UKMTO (lag 1 día) | Conteo de incidentes del día anterior |
| `prev_cat_Attack` | UKMTO (lag 1 día) | Ataques reportados el día anterior |
| `prev_cat_Hijack` | UKMTO (lag 1 día) | Secuestros reportados el día anterior |
| `prev_cat_Suspicious Activity` | UKMTO (lag 1 día) | Actividad sospechosa del día anterior |
| `prev_cat_Advisory` | UKMTO (lag 1 día) | Avisos del día anterior |
| `rolling_3d_incidents` | UKMTO (lag 1 día) | Media móvil de incidentes (3 días previos) |
| `rolling_7d_incidents` | UKMTO (lag 1 día) | Media móvil de incidentes (7 días previos) |
| `gdelt_tone_iran_israel` | GDELT | Tono promedio de noticias Irán-Israel |
| `gdelt_vol_conflict_attack` | GDELT | Volumen de noticias de conflicto/ataque |
| `gdelt_vol_iran_israel` | GDELT | Volumen de noticias Irán-Israel |
| `gdelt_vol_maritime` | GDELT | Volumen de noticias marítimas |
| `rss_news_count` | RSS | Total de noticias publicadas ese día |
| `mentions_iran` | RSS | Menciones de Irán |
| `mentions_israel` | RSS | Menciones de Israel |
| `mentions_attack` | RSS | Menciones de vocabulario bélico |
| `day_of_week` | Temporal | Día de la semana (0=lunes) |
| `is_weekend` | Temporal | Indicador de fin de semana |

**Nota sobre Data Leakage:** Los features de UKMTO usan un lag de 1 día (`shift(1)`) aplicado **sobre la línea de tiempo completa** (incluyendo días sin incidentes) para evitar fuga de información. El conteo y categorías del mismo día NO se usan como features.

## Modelos Comparados

| Modelo | F1 (WF-CV) | F1 (Test) | Precision | Recall | Umbral | Rol |
|--------|------------|-----------|-----------|--------|--------|-----|
| Logistic Regression | 0.213 | 0.326 | 0.219 | 0.636 | 0.50 | Baseline del curso |
| **Naive Bayes** | 0.292 | **0.379** | 0.234 | 1.000 | 0.35 | Mejor modelo |
| KNN (k=3) | 0.092 | 0.138 | 0.111 | 0.182 | 0.10 | Modelo del curso |
| Random Forest | 0.091 | 0.000 | 0.000 | 0.000 | 0.50 | Modelo adicional |

Se seleccionó **Naive Bayes** como modelo final por tener el mejor F1-Score en test (0.379) y un recall perfecto (1.00), lo que significa que detecta todos los incidentes reales aunque a costa de generar alarmas falsas. En un contexto de seguridad marítima, maximizar el recall (no perder incidentes) es preferible a maximizar la precisión.

### Análisis de Resultados

Los scores son modestos, lo cual es esperable dado:
- **Dataset pequeño:** Solo 203 días con 39 incidentes positivos (19.2%).
- **Desbalance de clases:** La clase mayoritaria (sin incidente) domina con 80.8%.
- **Validación temporal estricta:** Se usa Walk-Forward CV y split temporal (no aleatorio), lo que es más realista pero más difícil para el modelo.
- **Features limitados:** Las fuentes OSINT (RSS, GDELT) tienen cobertura parcial sobre la ventana de análisis.

## Limitaciones

1. **OpenSky descartado:** Solo se obtuvo un snapshot (1 día de datos reales vs 202 con ceros). Los features de aviación fueron eliminados del pipeline por constituir ruido estadístico.
2. **Noticias no históricas:** Los feeds RSS solo capturan noticias recientes (~50 días de cobertura de 203 totales). Los días sin cobertura mediática se rellenan con ceros.
3. **Tamaño del dataset:** 203 días, 39 con incidentes. Es un dataset pequeño y desbalanceado para ML.
4. **Autocorrelación temporal:** Los incidentes UKMTO tienden a ocurrir en rachas. Los features temporales (`rolling_3d`, `rolling_7d`) capturan esta tendencia.
5. **Datos muestrales:** Los resultados reflejan patrones observados en la muestra, no predicciones operativas de seguridad.
6. **Rendimiento modesto:** El mejor F1-Score (0.379) refleja la dificultad real de predecir eventos geopolíticos con datos OSINT limitados. Esto es coherente con la literatura sobre predicción de conflictos.

## Estructura del Repositorio

```
├── data/                         # Datasets procesados
│   ├── news_dataset.csv          # Noticias extraídas de RSS
│   ├── gdelt_historical.csv      # Datos históricos de GDELT
│   └── integrated_dataset.csv    # Dataset multifuente integrado (203 días)
├── src/                          # Scripts de procesamiento
│   ├── data_acquisition.py       # Extracción de noticias RSS
│   ├── data_integration.py       # Limpieza e integración de fuentes
│   ├── gdelt_incremental.py      # Extracción incremental de GDELT
│   └── ml_pipeline.py            # Entrenamiento y evaluación de modelos
├── models/                       # Modelos entrenados
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_cols.pkl
│   └── model_results.json
├── dashboard/                    # Dashboard web (Streamlit)
│   └── app.py
├── generar_mapa_aviones.py       # Mapa de movilidad aérea (Folium)
├── procesar_ukmto.py             # Procesamiento de datos UKMTO
├── README.md                     # Este archivo
└── requirements.txt              # Dependencias
```

## Instrucciones de Instalación y Ejecución

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Extraer noticias (requiere conexión a internet)
python src/data_acquisition.py

# 3. Integrar fuentes en un solo dataset
python src/data_integration.py

# 4. Entrenar y evaluar modelos
python src/ml_pipeline.py

# 5. Ejecutar el dashboard
streamlit run dashboard/app.py
```

## Declaración de Uso de IA

Se utilizó inteligencia artificial (Gemini / Claude) como asistente de programación para:
- Redacción y depuración de código Python.
- Estructuración del pipeline de datos.
- Revisión crítica de decisiones metodológicas (detección de data leakage).

Todas las salidas fueron revisadas, verificadas y ajustadas por el equipo.
