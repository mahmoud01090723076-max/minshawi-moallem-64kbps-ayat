"""Mandatory gate: every mp3's real duration must equal the span its boundaries give.

The boundary times live in report.csv (the pipeline's own record). File NNN_k covers
from boundary k-1 to boundary k; file NNN_000 covers 0 to boundary 0; the last file
ends at the manifest's last end. Any file whose real duration is off by more than
--tol (default 50 ms) sends the surah back: it means a cut was written to one file and
the boundaries recorded for another (surah 078_004/078_005 was exactly this).

usage: duration_gate.py --build build [--surahs 001,078] [--tol 0.05]
"""
import argparse
import csv
import json
import os
import subprocess
import sys


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "0", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return -1.0


def check(surah_dir, tol=0.05):
    s = os.path.basename(surah_dir)
    rep = os.path.join(surah_dir, "report.csv")
    man = os.path.join(surah_dir, "manifest.json")
    if not (os.path.exists(rep) and os.path.exists(man)):
        return s, None, [("missing report.csv/manifest.json",)]
    rows = []
    raw_rows = list(csv.DictReader(open(rep, newline="", encoding="utf-8")))
    for r in raw_rows:
        try:
            rows.append((int(r["boundary"]), float(r["time"])))
        except (KeyError, TypeError, ValueError):
            continue
    rows.sort()
    if not rows:
        return s, None, [("no boundary rows",)]
    rep_times = sorted(t for _, t in rows)
    manifest = json.load(open(man, encoding="utf-8"))
    ay = manifest["ayahs"]
    # the manifest's own internal boundaries must be the report.csv times
    man_edges = sorted([float(a["start"]) for a in ay[1:]] + [float(a["end"]) for a in ay[:-1]])
    problems = []
    # Every boundary the surah has must be in the report: a truncated report (a write
    # that dropped its last rows) let a round-trip verify 6 of 73 boundaries and pass.
    expected = len(ay)   # one row per file: boundary 0 through the last end
    if len(rows) != expected:
        problems.append(("report.csv has %d rows, the surah has %d boundaries"
                         % (len(rows), expected),))
    last_end = float(ay[-1]["end"])
    extra = [t for t in rep_times
             if not any(abs(t - m) < 0.006 for m in man_edges)
             and abs(t - last_end) > 0.006 and t > 0.001]
    if extra:
        problems.append(("report.csv times missing from manifest", extra[:6]))
    # a cut that madd_pass moved but could not verify in silence must never ship
    for r in raw_rows:
        if str(r.get("status", "")).upper() == "SNAP_NONE":
            problems.append(("boundary %s SNAP_NONE" % r.get("boundary"), r.get("note", "")))
    checked = 0
    for a in ay:
        f = a["file"]
        exp = float(a["end"]) - float(a["start"])
        p = os.path.join(surah_dir, f)
        if not os.path.exists(p):
            problems.append((f, "missing file"))
            continue
        got = duration(p)
        checked += 1
        if abs(got - exp) > tol:
            problems.append((f, round(exp, 3), round(got, 3), round(got - exp, 3)))
    return s, checked, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--surahs", default="")
    ap.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()
    wanted = [x.strip().zfill(3) for x in args.surahs.split(",") if x.strip()]
    dirs = []
    for name in sorted(os.listdir(args.build)):
        d = os.path.join(args.build, name)
        if not os.path.isdir(d) or name.startswith("_") or name.startswith("."):
            continue
        if not os.path.exists(os.path.join(d, "manifest.json")):
            # .git, build-kit, scripts: not surah folders, so not gate failures
            continue
        # only surah dirs (NNN): build-kit/, scripts/, .git/ are not surahs
        if not (len(name) == 3 and name.isdigit()):
            continue
        if wanted and name not in wanted:
            continue
        dirs.append(d)
    bad_total = 0
    print("surah files bad")
    for d in dirs:
        s, n, problems = check(d, args.tol)
        if n is None:
            print("%s - %s" % (s, problems))
            bad_total += 1
            continue
        print("%s %d %d" % (s, n, len(problems)))
        for p in problems:
            print("   ", p)
        if problems:
            bad_total += 1
    print("\nsurahs failing the duration gate: %d of %d" % (bad_total, len(dirs)))
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
