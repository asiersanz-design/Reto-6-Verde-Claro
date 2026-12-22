import requests
import time
import math
import pandas as pd
from bs4 import BeautifulSoup

headers = {"User-Agent": "Reto6-Verde-Claro-WebScraping/1.0"}

df_original = pd.read_csv("data/resenas_puzztime.csv", dtype=str)

meses = {
    "2026-04": 2266,
    "2026-06": 4203,
    "2026-08": 1775,
    "2026-09": 414
}

ids_existentes = set(df_original["id_resena"])

print("Reseñas existentes:", len(ids_existentes))

def obtener_texto(elemento):
    return elemento.get_text(strip=True) if elemento else None

def obtener_atributo(elemento, atributo):
    return elemento.get(atributo) if elemento else None

datos_nuevos = []

for mes, cantidad in meses.items():
    numero_paginas = math.ceil(cantidad / 50)

    for pagina in range(1, numero_paginas + 1):
        url = f"https://isoto-mondragon.github.io/puzztime-resenas/meses/{mes}/pagina-{pagina}.html"

        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

        except requests.exceptions.RequestException as error:
            print("Error en", mes, "- Página:", pagina, error)
            time.sleep(1)
            continue

        soup = BeautifulSoup(response.content, "html.parser")
        resenas = soup.find_all("article", class_="resena")

        for resena in resenas:
            id_resena = resena.get("id")

            if id_resena and id_resena not in ids_existentes:
                datos_nuevos.append({
                    "id_resena": id_resena,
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

                ids_existentes.add(id_resena)

        print(mes, "- Página:", pagina)

        time.sleep(1)

df_nuevas = pd.DataFrame(datos_nuevos)

df_final = pd.concat([df_original, df_nuevas], ignore_index=True)

print("Reseñas originales:", len(df_original))
print("Reseñas recuperadas:", len(df_nuevas))
print("Total de reseñas:", len(df_final))
print("Duplicados:", df_final.duplicated(subset=["id_resena"]).sum())

df_final.to_csv("data/resenas_puzztime_completo.csv", index=False, encoding="utf-8-sig")