import json
import os
import urllib.request

URL = "https://buildforlong.com/api/v1/products"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "products.json")


def collect():
    # Une seule requête, avec une identification claire.
    req = urllib.request.Request(URL, headers={"User-Agent": "AllYouNeed237-Module5/1.0 (pedagogique)"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("Catalogue sauvegardé :", OUT, "-", len(data), "produits")


if __name__ == "__main__":
    collect()
