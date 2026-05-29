import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import json

def procesar_texto():
    print("Cargando 50 incidentes históricos extraídos del scraping avanzado...")
    
    archivo_crudo = "ukmto_raw_data.json"
    try:
        with open(archivo_crudo, "r", encoding="utf-8") as f:
            datos_crudos = json.load(f)
    except Exception as e:
        print(f"Error cargando JSON crudo: {e}")
        return

    # Normalizar las claves que vienen del scraping
    for d in datos_crudos:
        if "Title" in d:
             d["id_incidente"] = d.pop("Title")
        if "Date" in d:
             d["fecha"] = d.pop("Date")
        if "Description" in d:
             d["descripcion"] = d.pop("Description")
             
        # Inferir la categoría desde el título ya que no se extrajo explícitamente en una columna aparte
        titulo = d.get("id_incidente", "")
        if "Hijack" in titulo:
             d["categoria"] = "Hijack"
        elif "Attack" in titulo:
             d["categoria"] = "Attack"
        elif "Suspicious" in titulo:
             d["categoria"] = "Suspicious Activity"
        else:
             d["categoria"] = "Advisory"

    df = pd.DataFrame(datos_crudos)

    print(f"Vectorizando {len(df)} incidentes para Machine Learning...")
    vectorizador = TfidfVectorizer(stop_words='english', max_features=150)
    vectores = vectorizador.fit_transform(df['descripcion'])

    matriz_vectores = vectores.toarray()
    palabras_clave = vectorizador.get_feature_names_out()
    
    # Prefix "vec_" for numerical vectors indicating tf-idf weight of each word
    df_vectores = pd.DataFrame(matriz_vectores, columns=[f"vec_{p}" for p in palabras_clave])
    
    # Concatenate the text/categorical info with the mathematical vectors
    df_final = pd.concat([df, df_vectores], axis=1)

    archivo_csv = "ukmto_dataset_vectorizado.csv"
    archivo_json = "ukmto_incidentes_base.json"
    
    df_final.to_csv(archivo_csv, index=False)
    with open(archivo_json, 'w', encoding="utf-8") as jf:
        json.dump(datos_crudos, jf, indent=4, ensure_ascii=False)

    print(f"\\n¡Proceso de Machine Learning finalizado (Dataset expandido a 50 incidentes)!")
    print(f"- Datos estructurados almacenados en: {archivo_json}")
    print(f"- Dataset con vectorización guardado en: {archivo_csv}")

if __name__ == "__main__":
    procesar_texto()
