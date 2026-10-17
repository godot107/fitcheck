"""Demo: is a grid operator's demand forecast biased? EIA-930 hourly data (no API key), 2024 by default.

Two questions for one balancing authority (ERCOT, Texas, by default):
  1. Daily forecast error in %: (forecast - actual) / actual over each day's total energy. Is the average
     different from zero, and how sure can we be? Days in a row share weather, so they are not independent.
  2. Hours per day the forecast misses by more than 5%: a count, usually more variable than Poisson.

  PYTHONPATH=src python demos/energy.py [--ba ERCO] [--year 2024] [--raw-dir ../grid-mining/data/raw]

EIA stamps the end of each hour in UTC; days here are UTC days. Some operators' forecasts are stamped an
hour early in EIA-930, which shifts hours within a day but barely moves daily totals.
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

URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
COLS = {"Balancing Authority": "ba", "UTC Time at End of Hour": "utc",
        "Demand Forecast (MW)": "forecast", "Demand (MW)": "demand"}


def raw_file(year, half, raw_dir):
    name = f"EIA930_BALANCE_{year}_{half}.csv"
    if raw_dir and (Path(raw_dir) / name).exists():
        return Path(raw_dir) / name
    dest = ROOT / "data" / "eia930" / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL.format(year=year, half=half),
                                     headers={"User-Agent": "fitcheck (contact@willieman.com)"})
        dest.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    return dest


def load(ba, year, raw_dir=None):
    frames = []
    for half in ("Jan_Jun", "Jul_Dec"):
        df = pd.read_csv(raw_file(year, half, raw_dir), usecols=list(COLS), thousands=",", low_memory=False)
        frames.append(df.rename(columns=COLS).query("ba == @ba"))
    df = pd.concat(frames)
    df["utc"] = pd.to_datetime(df["utc"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    df = df.dropna(subset=["forecast", "demand"]).query("demand > 0 and forecast > 0").sort_values("utc")
    df["day"] = df["utc"].dt.floor("D")
    df["miss"] = (df["forecast"] - df["demand"]).abs() / df["demand"] > 0.05
    daily = df.groupby("day").agg(forecast=("forecast", "sum"), demand=("demand", "sum"),
                                  hours=("demand", "size"), miss_hours=("miss", "sum"))
    daily = daily[daily["hours"] == 24]  # complete days only
    daily["error_pct"] = 100 * (daily["forecast"] - daily["demand"]) / daily["demand"]
    return daily


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ba", default="ERCO")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--raw-dir", help="folder that already holds EIA930_BALANCE_<year>_<half>.csv files")
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args()
    daily = load(a.ba, a.year, a.raw_dir)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    stem = f"energy_{a.ba.lower()}_{a.year}"
    for col, kind, label in [("error_pct", "real", f"{a.ba} {a.year}: daily demand-forecast error, % of actual"),
                             ("miss_hours", "count", f"{a.ba} {a.year}: hours per day with a forecast miss over 5%")]:
        r = analyze(daily[col].values, kind=kind, sims=a.sims, figure_path=out / f"{stem}_{col}.png")
        (out / f"{stem}_{col}.json").write_text(json.dumps(r, indent=2))
        md = to_markdown(r, label)
        (out / f"{stem}_{col}.md").write_text(md)
        print(md, "\n")


if __name__ == "__main__":
    main()
