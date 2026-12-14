import requests
from bs4 import BeautifulSoup

url = "https://isoto-mondragon.github.io/puzztime-resenas/"

headers = {"User-Agent": "Reto6-Verde-Claro-WebScraping/1.0"}

response = requests.get(url, headers=headers, timeout=10)
response.raise_for_status()

print(response.status_code)

soup = BeautifulSoup(response.content, "html.parser")

print(soup.title.get_text())