import io, os, zipfile, requests

USER = "shivajakkula06"
REPO = "plant-disease-telugu"
BRANCH = "main"

BASE = f"https://raw.githubusercontent.com/{USER}/{REPO}/{BRANCH}/data"
OUT = "dataset"

TRAIN = ["tomato", "potato", "rice"]
FIELD = ["tomato_plantdoc", "potato_plantdoc"]

def fetch(url, out_dir):
    print(f"Downloading: {url}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(out_dir)
        

def main():
    os.makedirs(OUT, exist_ok=True)
    for crop in TRAIN:
        fetch(f"{BASE}/train/{crop}.zip", f"{OUT}/train")
    for name in FIELD:
        try:
            fetch(f"{BASE}/field_test/{name}.zip", f"{OUT}/field_test")
        except Exception as e:
            print(f"[skip] {name}: {e}")
    print("\n✅ Data ready at:", OUT)

if __name__ == "__main__":
    main()