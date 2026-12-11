from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
output = root / "data" / "raw" / "credit_default.xls"
output.parent.mkdir(parents=True, exist_ok=True)

url = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)

print("Téléchargement depuis UCI...")
with urlopen(url, timeout=90) as response:
    archive_bytes = response.read()

with ZipFile(BytesIO(archive_bytes)) as archive:
    files = [name for name in archive.namelist() if name.lower().endswith(".xls")]
    if len(files) != 1:
        raise ValueError(f"Contenu inattendu dans le ZIP : {archive.namelist()}")
    output.write_bytes(archive.read(files[0]))

print(f"Fichier téléchargé : {output}")
