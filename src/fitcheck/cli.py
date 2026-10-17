"""fitcheck data.csv --column col [--kind positive|real|count|binary] [--sims 1000] [--unordered] [--out report.md]"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .pipeline import analyze
from .report import to_markdown


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--column", required=True)
    p.add_argument("--kind", choices=["positive", "real", "count", "binary"])
    p.add_argument("--sims", type=int, default=1000)
    p.add_argument("--unordered", action="store_true", help="rows have no meaningful order: skip the dependence check")
    p.add_argument("--out", help="write the markdown report here (JSON goes next to it)")
    a = p.parse_args(argv)
    fig = Path(a.out).with_suffix(".png") if a.out else None
    r = analyze(pd.read_csv(a.csv)[a.column].values, kind=a.kind, sims=a.sims, ordered=not a.unordered, figure_path=fig)
    md = to_markdown(r, f"{Path(a.csv).name}:{a.column}")
    if a.out:
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(r, indent=2))
    print(md)


if __name__ == "__main__":
    main()
