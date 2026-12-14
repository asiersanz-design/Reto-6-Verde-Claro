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

resena = resenas[0]

id_resena = resena.get("id")
valoracion = resena.find("span", class_="estrellas").get("data-rating")
fecha_envio = resena.find("time", class_="fecha-envio").get("datetime")

print("ID:", id_resena)
print("Valoración:", valoracion)
print("Fecha de envío:", fecha_envio)

fecha_actualizacion = resena.find("time", class_="fecha-actualizacion").get("datetime")
paquete = resena.find("dd", class_="paquete").get_text(strip=True)
idioma = resena.find("dd", class_="idioma").get_text(strip=True)
dispositivo = resena.find("dd", class_="dispositivo").get_text(strip=True)
version = resena.find("dd", class_="version").get_text(strip=True)
codigo_version = resena.find("dd", class_="codigo-version").get_text(strip=True)

texto = resena.find("p", class_="texto")
texto = texto.get_text(strip=True) if texto else None

enlace = resena.find("a", class_="enlace")
enlace = enlace.get("href") if enlace else None

print("Fecha de actualización:", fecha_actualizacion)
print("Paquete:", paquete)
print("Idioma:", idioma)
print("Dispositivo:", dispositivo)
print("Versión:", version)
print("Código de versión:", codigo_version)
print("Texto:", texto)
print("Enlace:", enlace)