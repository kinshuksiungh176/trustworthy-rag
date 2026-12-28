"""Download public web pages listed in a text file (one URL per line) into data/raw as .html files."""
import os
import re
import sys
import time

import requests

def main(url_file: str, out_dir: str = "data/raw") -> None:
    os.makedirs(out_dir, exist_ok=True)
    urls = [u.strip() for u in open(url_file) if u.strip() and not u.startswith("#")]
    for url in urls:
        path = url.lower().split("//", 1)[-1].split("/", 1)[-1]          # drop the domain
        path = re.sub(r"(index)?\.html?$", "", path)
        name = (re.sub(r"[^a-z0-9]+", "_", path).strip("_") or "page")[:80] + ".html"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"skipped {url}: {exc}")
            continue
        # Save the raw bytes. resp.text would guess ISO-8859-1 when the server sends no charset
        # (CDC does), turning "Español" into "EspaÃ±ol" before we ever wrote it to disk.
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(resp.content)
        print(f"saved {name}")
        time.sleep(1)  # be polite to the server

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/urls.txt")
