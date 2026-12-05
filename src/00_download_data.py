import os, requests, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

BUCKET_URL = "https://physionet-open.s3.amazonaws.com"
PREFIX = "challenge-2019/1.0.0/training/"
DEST_DIR = os.path.join("data", "raw")
os.makedirs(os.path.join(DEST_DIR, "training_setA"), exist_ok=True)
os.makedirs(os.path.join(DEST_DIR, "training_setB"), exist_ok=True)

print("1/2 Listing files on PhysioNet S3...")
keys, token = [], None
while True:
    params = {"list-type": "2", "prefix": PREFIX}
    if token: params["continuation-token"] = token
    r = requests.get(BUCKET_URL, params=params, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    keys.extend([e.find("{*}Key").text for e in root.findall(".//{*}Contents") if e.find("{*}Key").text.endswith(".psv")])
    trunc = root.find("{*}IsTruncated")
    if trunc is not None and trunc.text == "true": token = root.find("{*}NextContinuationToken").text
    else: break
print(f"2/2 Downloading {len(keys)} patient files...")
session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))

def download_file(key):
    parts = key.split("/")
    local_path = os.path.join(DEST_DIR, parts[-2], parts[-1])
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0: return
    resp = session.get(f"{BUCKET_URL}/{key}", timeout=30)
    resp.raise_for_status()
    with open(local_path, "wb") as f: f.write(resp.content)

with ThreadPoolExecutor(max_workers=24) as ex: list(tqdm(ex.map(download_file, keys), total=len(keys)))
print("Download complete!")
