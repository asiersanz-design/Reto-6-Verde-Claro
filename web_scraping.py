import requests
import time
import math
from bs4 import BeautifulSoup
import pandas as pd

headers = {"User-Agent": "Reto6-Verde-Claro-WebScraping/1.0"}

meses = {
    "2025-06": 1,
    "2025-11": 13,
    "2025-12": 26,
    "2026-01": 2288,
    "2026-02": 1878,
    "2026-03": 2116,
    "2026-04": 2266,
    "2026-05": 2543,
    "2026-06": 4203,
    "2026-07": 3196,
    "2026-08": 1775,
    "2026-09": 414
}

def obtener_texto(elemento):
    return elemento.get_text(strip=True) if elemento else None

def obtener_atributo(elemento, atributo):
    return elemento.get(atributo) if elemento else None

datos = []
total_resenas = 0
total_errores = 0

for mes, cantidad in meses.items():
    numero_paginas = math.ceil(cantidad / 50)

    for pagina in range(1, numero_paginas + 1):
        url = f"https://isoto-mondragon.github.io/puzztime-resenas/meses/{mes}/pagina-{pagina}.html"

        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

        except requests.exceptions.RequestException as error:
            total_errores += 1
            print("Error en", mes, "- Página:", pagina, error)
            time.sleep(1)
            continue

        soup = BeautifulSoup(response.content, "html.parser")
        resenas = soup.find_all("article", class_="resena")

        total_resenas += len(resenas)

        for resena in resenas:
            datos.append({
                "id_resena": resena.get("id"),
                "valoracion": obtener_atributo(resena.find("span", class_="estrellas"), "data-rating"),
                "fecha_envio": obtener_atributo(resena.find("time", class_="fecha-envio"), "datetime"),
                "fecha_actualizacion": obtener_atributo(resena.find("time", class_="fecha-actualizacion"), "datetime"),
                "paquete": obtener_texto(resena.find("dd", class_="paquete")),
                "idioma": obtener_texto(resena.find("dd", class_="idioma")),
                "dispositivo": obtener_texto(resena.find("dd", class_="dispositivo")),
                "version": obtener_texto(resena.find("dd", class_="version")),
                "codigo_version": obtener_texto(resena.find("dd", class_="codigo-version")),
                "texto": obtener_texto(resena.find("p", class_="texto")),
                "enlace": obtener_atributo(resena.find("a", class_="enlace"), "href")
            })

        print(mes, "- Página:", pagina, "- Reseñas:", len(resenas))

        time.sleep(1)

print("Total de reseñas:", total_resenas)
print("Total de reseñas extraídas:", len(datos))
print("Total de errores:", total_errores)

df = pd.DataFrame(datos)

print(df.head())
print("Dimensiones del DataFrame:", df.shape)

print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\nReseñas duplicadas:")
print(df.duplicated(subset=["id_resena"]).sum() if not df.empty else 0)

print("\nTotal esperado:", sum(meses.values()))
print("Total extraído:", len(df))
print("Diferencia:", sum(meses.values()) - len(df))

df.to_csv("data/resenas_puzztime.csv", index=False, encoding="utf-8-sig")

print("Archivo CSV guardado correctamente.")