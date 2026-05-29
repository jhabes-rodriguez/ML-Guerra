import requests
import folium
import csv
import math
from folium import DivIcon
from folium.plugins import AntPath

def obtener_datos_opensky(usuario=None, contrasena=None):
    # Zona del conflicto de Oriente Medio
    url = "https://opensky-network.org/api/states/all?lamin=23.0&lomin=33.0&lamax=40.0&lomax=65.0"
    
    try:
        if usuario and contrasena and usuario != "usuario":
            response = requests.get(url, auth=(usuario, contrasena))
        else:
            print("Descargando telemetría de radares abiertos...")
            response = requests.get(url)
            
        response.raise_for_status() 
        datos = response.json()
        estados = datos.get('states')
        return estados if estados is not None else []
    except requests.exceptions.RequestException as e:
        print(f"Error al conectar con la API: {e}")
        return []

def guardar_en_csv(estados):
    if not estados: return
    archivo_csv = "datos_aviones_conflicto.csv"
    encabezados = [
        "icao24", "codigo_vuelo", "pais_origen", "tiempo_posicion", 
        "ultimo_contacto", "longitud", "latitud", "altitud_barometrica", 
        "en_tierra", "velocidad", "direccion", "velocidad_vertical", 
        "sensores", "altitud_geo", "squawk", "spi", "fuente_posicion"
    ]
    with open(archivo_csv, mode='w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(encabezados)
        for estado in estados:
            escritor.writerow(estado)

def calcular_destino(lat, lon, direccion, velocidad_ms, tiempo_minutos=15):
    # Proyecta una coordenada basándose en la trayectoria actual (heading/velocidad)
    distancia_km = (velocidad_ms * 60 * tiempo_minutos) / 1000.0
    R = 6371.0 # Radio de la Tierra en km
    
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    dir_r = math.radians(direccion)
    
    lat_dest = math.asin(
        math.sin(lat_r) * math.cos(distancia_km / R) +
        math.cos(lat_r) * math.sin(distancia_km / R) * math.cos(dir_r)
    )
    lon_dest = lon_r + math.atan2(
        math.sin(dir_r) * math.sin(distancia_km / R) * math.cos(lat_r),
        math.cos(distancia_km / R) - math.sin(lat_r) * math.sin(lat_dest)
    )
    return math.degrees(lat_dest), math.degrees(lon_dest)

def crear_mapa(estados):
    if not estados:
        print("No hay aeronaves detectadas en este momento.")
        return

    print("Generando sistema táctico con iconos de aviones y trayectorias predictivas...")
    mapa = folium.Map(location=[32.0, 44.0], zoom_start=5, tiles='CartoDB dark_matter')
    
    for estado in estados:
        latitud = estado[6]
        longitud = estado[5]
        direccion = estado[10]  # Curso verdadero (grados desde el Norte)
        velocidad = estado[9]   # Velocidad m/s
        en_tierra = estado[8]   # True si está en tierra
        
        if latitud is not None and longitud is not None:
            ang = direccion if direccion is not None else 0 
            
            # 1. Icono táctico: Avión SVG rojo rotando en base a su rumbo 'direccion'
            html_svg = f"""
            <div style="transform: rotate({ang}deg); width: 24px; height: 24px; margin-left: -12px; margin-top: -12px; transform-origin: center;">
                <svg width="24" height="24" viewBox="0 0 24 24">
                  <path fill="#EF4444" stroke="#FFFFFF" stroke-width="0.8" d="M21,16V14L13,9V3.5A1.5,1.5 0 0,0 11.5,2A1.5,1.5 0 0,0 10,3.5V9L2,14V16L10,13.5V19L8,20.5V22L11.5,21L15,22V20.5L13,19V13.5L21,16Z"/>
                </svg>
            </div>
            """
            
            codigo = str(estado[1]).strip() if estado[1] else "NO-ID"
            pais = estado[2] if estado[2] else "Desconocido"
            vel_kmh = round(velocidad * 3.6) if velocidad else 0
            
            folium.Marker(
                location=[latitud, longitud],
                icon=DivIcon(html=html_svg),
                popup=f"<div style='font-family: monospace; font-size: 11px;'><b>{codigo}</b><br>TIPO: {pais}<br>VEL: {vel_kmh} KM/H</div>"
            ).add_to(mapa)
            
            # 2. Animación de Trayectoria Predictiva: Proyectamos dónde estará en los próximos 15 min si no cambia de rumbo
            if direccion is not None and velocidad is not None and velocidad > 5 and not en_tierra:
                lat_d, lon_d = calcular_destino(latitud, longitud, direccion, velocidad, tiempo_minutos=15)
                
                # AntPath es una línea viva, muestra animación tipo "radar trazador"
                AntPath(
                    locations=[[latitud, longitud], [lat_d, lon_d]],
                    color="#f8a5a5",     # Trazo casi transparente
                    pulse_color="#EF4444", # Hormiga roja animada indicando la dirección
                    delay=600,           # Velocidad de latido de la línea (milisegundos)
                    weight=2,
                    opacity=0.3,
                    dash_array=[10, 20]  # Espaciado de la animación
                ).add_to(mapa)

    archivo_mapa = "mapa_aviones_conflicto.html"
    mapa.save(archivo_mapa)
    print("¡Sistema de Inteligencia actualizado con éxito!")

if __name__ == "__main__":
    aviones = obtener_datos_opensky()
    guardar_en_csv(aviones)
    crear_mapa(aviones)
