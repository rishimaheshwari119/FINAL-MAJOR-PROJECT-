#!/usr/bin/env python3
"""
Capture end-to-end full-page screenshots of the 6 application pages.
Runs headless Chrome with virtual-time-budget to ensure full React hydration and chart rendering.
"""

import subprocess
import time
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUTPUT_DIR = Path("outputs/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PAGES = [
    ("01_dashboard.png", "http://127.0.0.1:5173/dashboard"),
    ("02_product_checker.png", "http://127.0.0.1:5173/product-checker"),
    ("03_model_comparison.png", "http://127.0.0.1:5173/model-comparison"),
    ("04_network_analysis.png", "http://127.0.0.1:5173/network-analysis"),
    ("05_clustering_explainability.png", "http://127.0.0.1:5173/clustering-explainability"),
    ("06_reports_exports.png", "http://127.0.0.1:5173/reports"),
]

def main():
    print("=" * 60)
    print("CAPTURING APPLICATION SCREENSHOTS FOR 6 PAGES")
    print("=" * 60)

    for idx, (filename, url) in enumerate(PAGES):
        out_path = OUTPUT_DIR / filename
        print(f"Capturing: {url} -> {out_path} ...", end=" ", flush=True)

        user_data_dir = f"/tmp/chrome_ss_prof_{idx}_{int(time.time())}"
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={user_data_dir}",
            "--window-size=1440,960",
            "--virtual-time-budget=4000",
            f"--screenshot={out_path.resolve()}",
            url,
        ]

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if out_path.exists() and out_path.stat().st_size > 5000:
                print(f"OK ({out_path.stat().st_size:,} bytes)")
            else:
                print(f"FAILED ({res.stderr[:200]})")
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(1)

    print("=" * 60)
    print("All screenshots captured:")
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
