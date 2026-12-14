import requests
from bs4 import BeautifulSoup

url = "https://isoto-mondragon.github.io/puzztime-resenas/meses/2026-06/pagina-2.html"

headers = {"User-Agent": "Reto6-Verde-Claro-WebScraping/1.0"}

response = requests.get(url, headers=headers, timeout=10)
response.raise_for_status()

print(response.status_code)

soup = BeautifulSoup(response.content, "html.parser")

print(soup.title.get_text())

resenas = soup.find_all("article", class_="resena")

print("Número de reseñas:", len(resenas))

def obtener_texto(elemento):
    return elemento.get_text(strip=True) if elemento else None

def obtener_atributo(elemento, atributo):
    return elemento.get(atributo) if elemento else None

datos = []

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

print(datos[0])
print("Total de reseñas extraídas:", len(datos))