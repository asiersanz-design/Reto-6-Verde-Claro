import requests
import time
from bs4 import BeautifulSoup
import math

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

        print(mes, "- Página:", pagina, "- Reseñas:", len(resenas))

        time.sleep(1)

print("Total de reseñas:", total_resenas)
print("Total de errores:", total_errores)
