"""下载 UCI Auto MPG 数据集并记录来源与 SHA-256 校验码。"""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
TARGET = ROOT / "data/raw/auto-mpg.data"
MANIFEST = ROOT / "data/source_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...", flush=True)
    urllib.request.urlretrieve(URL, TARGET)
    digest = sha256(TARGET)
    manifest = {
        "dataset": "UCI Auto MPG",
        "source_url": URL,
        "doi": "https://doi.org/10.24432/C5859H",
        "license": "CC BY 4.0",
        "filename": TARGET.name,
        "bytes": TARGET.stat().st_size,
        "sha256": digest,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {TARGET} ({manifest['bytes']:,} bytes, sha256={digest[:12]}...)")


if __name__ == "__main__":
    main()
