"""
Download and verify authentic Delhivery Logistics Telemetry dataset.
"""

from pathlib import Path
import urllib.request
import sys
import time
from src.config import settings

RAW_DATA_FILE = settings.raw_csv_path
RAW_DATA_DIR = RAW_DATA_FILE.parent
DOWNLOAD_URL = settings.raw_data_url


def download_delhivery_data() -> Path:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_FILE.exists() and RAW_DATA_FILE.stat().st_size > 50_000_000:
        print(f"Dataset already exists at {RAW_DATA_FILE} ({RAW_DATA_FILE.stat().st_size:,} bytes)")
        return RAW_DATA_FILE

    print(f"Downloading authentic Delhivery dataset from CDN to {RAW_DATA_FILE}...")
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "CascadeETADataPipeline/1.0"})
    
    start_time = time.time()
    with urllib.request.urlopen(req) as response, open(RAW_DATA_FILE, "wb") as out_file:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        block_size = 1024 * 1024 # 1 MB chunks

        while True:
            chunk = response.read(block_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                pct = (downloaded / total_size) * 100
                sys.stdout.write(f"\rProgress: {downloaded / 1e6:.1f}MB / {total_size / 1e6:.1f}MB ({pct:.1f}%)")
                sys.stdout.flush()

    elapsed = time.time() - start_time
    print(f"\nDownload complete in {elapsed:.2f}s ({RAW_DATA_FILE.stat().st_size:,} bytes).")
    return RAW_DATA_FILE


if __name__ == "__main__":
    download_delhivery_data()