import os
import requests
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

BUCKET_URL = "https://physionet-open.s3.amazonaws.com"
PREFIX = "challenge-2019/1.0.0/training/"
DEST_DIR = os.path.join("data", "raw")

os.makedirs(os.path.join(DEST_DIR, "training_setA"), exist_ok=True)
os.makedirs(os.path.join(DEST_DIR, "training_setB"), exist_ok=True)

print("1/2 Buscando archivos en PhysioNet...")
keys = []
token = None
while True:
    params = {"list-type": "2", "prefix": PREFIX}
    if token:
        params["continuation-token"] = token
    r = requests.get(BUCKET_URL, params=params, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    for elem in root.findall(".//{*}Contents"):
        k = elem.find("{*}Key").text
        if k.endswith(".psv"):
            keys.append(k)
    trunc = root.find("{*}IsTruncated")
    if trunc is not None and trunc.text == "true":
        token = root.find("{*}NextContinuationToken").text
    else:
        break

print(f"2/2 Descargando {len(keys)} pacientes...")

session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
session.mount("https://", adapter)

def descargar(key):
    partes = key.split("/")
    ruta_local = os.path.join(DEST_DIR, partes[-2], partes[-1])
    if os.path.exists(ruta_local) and os.path.getsize(ruta_local) > 0:
        return
    resp = session.get(f"{BUCKET_URL}/{key}", timeout=30)
    resp.raise_for_status()
    with open(ruta_local, "wb") as f:
        f.write(resp.content)

with ThreadPoolExecutor(max_workers=24) as ex:
    list(tqdm(ex.map(descargar, keys), total=len(keys)))

print("¡Descarga completada!")
