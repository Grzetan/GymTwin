#!/usr/bin/env python3
"""Pobiera sam model MS-Human-700 (XML i siatki, bez kodu) do external/ms-human-700. Apache-2.0, ok. 25 MB."""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO, SHA = "BAAI/MS-Human-700", "58e19b7ffa8ad9cef4b90698596e2c761193a7ff"
OUT = (Path(__file__).resolve().parents[1] / "external" / "ms-human-700").resolve()
PREFIX = "msgym/MS-Human-700/"
XML = OUT / PREFIX / "MS-Human-700.xml"


def _get(name):
    path = (OUT / name).resolve()
    assert path.is_relative_to(OUT)
    if path.exists():
        return
    url = f"https://huggingface.co/{REPO}/resolve/{SHA}/{urllib.parse.quote(name)}"
    data = urllib.request.urlopen(url, timeout=60).read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def download():
    done = OUT / ".complete"
    if done.exists():
        return XML
    print("Pobieram MS-Human-700 (raz, ok. 25 MB)...", flush=True)
    info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{SHA}", timeout=30).read())
    names = [s["rfilename"] for s in info["siblings"]
             if s["rfilename"].startswith(PREFIX) and s["rfilename"].lower().endswith((".xml", ".stl", ".obj", ".msh", ".png"))]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_get, names))
    done.touch()
    return XML


if __name__ == "__main__":
    print(download())
