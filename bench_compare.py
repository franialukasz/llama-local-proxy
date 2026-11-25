#!/usr/bin/env python3
"""Compare two measured states of the Strata engine from bench_strata.py CSVs.

Usage: bench_compare.py <base-label> <new-label> [date]
Reads /home/lukasz/logs/run-<label>-<iteration>.csv for every iteration found,
reports median/mean/spread per benchmark kind, and the delta of the new state
against the base state. Writes /home/lukasz/logs/model-compare-<new>-<date>.json.

The decode noise band of this rig is about +/-12% per run, so a delta is only
read as real when it is larger than the spread of the samples it comes from.
"""
import csv
import datetime
import glob
import json
import statistics
import sys

LOG_DIR = "/home/lukasz/logs"
KINDS = {
    "prefill4k": "prompt_per_second",
    "prefill16k": "prompt_per_second",
    "decode512": "predicted_per_second",
}


def samples(label, kind, field):
    vals = []
    for path in sorted(glob.glob(f"{LOG_DIR}/run-{label}-*.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["kind"] != kind or row.get(field) in (None, ""):
                    continue
                vals.append(float(row[field]))
    return vals


def stats(vals):
    if not vals:
        return None
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 1),
        "mean": round(statistics.mean(vals), 1),
        "min": round(min(vals), 1),
        "max": round(max(vals), 1),
        "spread_pct": round((max(vals) - min(vals)) / statistics.median(vals) * 100, 1),
    }


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    base, new = sys.argv[1], sys.argv[2]
    date = sys.argv[3] if len(sys.argv) > 3 else datetime.date.today().isoformat()

    out, ok = {}, True
    for kind, field in KINDS.items():
        b, n = samples(base, kind, field), samples(new, kind, field)
        sb, sn = stats(b), stats(n)
        if not sb or not sn:
            print(f"{kind}: missing samples (base={len(b)} new={len(n)})")
            ok = False
            continue
        delta = (sn["median"] - sb["median"]) / sb["median"] * 100
        # a delta counts only when it clears the wider of the two sample spreads
        band = max(sb["spread_pct"], sn["spread_pct"]) / 2
        out[kind] = {
            "base": sb,
            "new": sn,
            "delta_pct": round(delta, 1),
            "noise_band_pct": round(band, 1),
            "verdict": "real" if abs(delta) > band else "within noise",
        }

    print(json.dumps(out, indent=1))
    path = f"{LOG_DIR}/model-compare-{new}-{date}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved:", path)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
