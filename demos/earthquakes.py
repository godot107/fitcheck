"""Demo: days between magnitude 6.5+ earthquakes, 2005-2024 (USGS). Writes reports/earthquake_gaps.md.

  PYTHONPATH=src python demos/earthquakes.py [--sims 1000]
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fitcheck import analyze  # noqa: E402
from fitcheck.report import to_markdown  # noqa: E402

URL = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2005-01-01&endtime=2025-01-01"
       "&minmagnitude=6.5&eventtype=earthquake&orderby=time-asc")


def load():
    path = ROOT / "data" / "usgs_m65_2005_2024.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "fitcheck (contact@willieman.com)"})
        path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    t = pd.to_datetime(pd.read_csv(path)["time"], format="ISO8601").sort_values()
    gaps = t.diff().dt.total_seconds().dropna() / 86400
    return gaps[gaps > 0].values


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args()
    (ROOT / "reports").mkdir(exist_ok=True)
    r = analyze(load(), kind="positive", sims=a.sims, figure_path=ROOT / "reports" / "earthquake_gaps.png")
    (ROOT / "reports" / "earthquake_gaps.json").write_text(json.dumps(r, indent=2))
    md = to_markdown(r, "days between M6.5+ earthquakes, 2005-2024")
    (ROOT / "reports" / "earthquake_gaps.md").write_text(md)
    print(md)
