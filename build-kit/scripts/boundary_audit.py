"""Audit: does any cut land inside a word?

Every boundary must sit between two words, never inside one. A cut inside a word
splits it across two files, and the listener hears half a word at the end of one
ayah and half at the start of the next.

The word spans come from <build>/NNN/words.json (the aligned ASR words the surah was
built from); the cut times come from report.csv, which is the record the files were
cut from. A boundary whose time is strictly inside a span - further than --margin
past the span's start and before its end - is reported.

A boundary is judged in this order (the owner's rule):
  1. level at the cut <= --level-max (-30 dB): it sits in silence and cannot split a
     word - ACCEPTED, no further check.
  2. level above -30 dB: it must either sit BETWEEN two words with at least --clear
     (30 ms) of clearance from both, or be verified by transcribing the two files.
  3. above -30 dB, inside a word span, and more than --defect (50 ms) from both span
     edges: a CONFIRMED DEFECT - the cut bites a real piece out of the word.

usage: boundary_audit.py --build build [--surahs 019,026] [--level-max -30]
"""
import argparse
import csv
import json
import os
import sys


def load(build, surah):
    rep = os.path.join(build, surah, "report.csv")
    wj = os.path.join(build, surah, "words.json")
    if not (os.path.exists(rep) and os.path.exists(wj)):
        return None
    rows = []
    for r in csv.DictReader(open(rep, newline="", encoding="utf-8")):
        try:
            rows.append((int(r["boundary"]), float(r["time"])))
        except (KeyError, TypeError, ValueError):
            continue
    rows.sort()
    data = json.load(open(wj, encoding="utf-8"))
    spans = data.get("spans") or data.get("words") or []
    spans = [(float(s), float(e), str(tk)) for s, e, tk in spans]
    return rows, spans


def audit(build, surah, level_max=-30.0, clear=0.03, defect=0.05):
    """Return (confirmed_defects, need_transcript, accepted_silence) for one surah."""
    rep = os.path.join(build, surah, "report.csv")
    wj = os.path.join(build, surah, "words.json")
    if not (os.path.exists(rep) and os.path.exists(wj)):
        return None
    rows = []
    for r in csv.DictReader(open(rep, newline="", encoding="utf-8")):
        try:
            rows.append((int(r["boundary"]), float(r["time"]), float(r.get("level") or 0.0)))
        except (KeyError, TypeError, ValueError):
            continue
    rows.sort()
    spans = json.load(open(wj, encoding="utf-8")).get("spans") or []
    spans = sorted((float(a), float(b), str(c)) for a, b, c in spans)
    if not rows:
        return [], [], 0
    last = rows[-1][0]
    defects, need, silence = [], [], 0
    for k, t, lvl in rows:
        if k == 0 or k == last:
            continue
        if lvl <= level_max:
            silence += 1
            continue
        inside = None
        for a, b, tk in spans:
            if a < t < b:
                inside = (a, b, tk)
                break
        if inside:
            a, b, tk = inside
            if t - a > defect and b - t > defect:
                defects.append((surah, k, round(t, 3), round(lvl, 1), tk, round(a, 3), round(b, 3)))
            else:
                need.append((surah, k, round(t, 3), round(lvl, 1), "inside %r but %.0f ms from an edge"
                             % (tk, 1000 * min(t - a, b - t))))
            continue
        # between two words: clearance from the nearest span edges
        before = max([b for a, b, _ in spans if b <= t] or [0.0])
        after = min([a for a, b, _ in spans if a >= t] or [t + 1e9])
        if min(t - before, after - t) >= clear:
            silence += 1
        else:
            need.append((surah, k, round(t, 3), round(lvl, 1), "only %.0f ms clearance"
                         % (1000 * min(t - before, after - t))))
    return defects, need, silence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--surahs", default="")
    ap.add_argument("--level-max", type=float, default=-30.0)
    ap.add_argument("--clear", type=float, default=0.03)
    ap.add_argument("--defect", type=float, default=0.05)
    args = ap.parse_args()
    wanted = [x.strip().zfill(3) for x in args.surahs.split(",") if x.strip()]
    dirs = []
    for name in sorted(os.listdir(args.build)):
        d = os.path.join(args.build, name)
        if not os.path.isdir(d) or not (len(name) == 3 and name.isdigit()):
            continue
        if wanted and name not in wanted:
            continue
        dirs.append(name)
    tot_d = tot_n = tot_s = 0
    checked = 0
    for s in dirs:
        got = audit(args.build, s, args.level_max, args.clear, args.defect)
        if got is None:
            continue
        defects, need, silence = got
        checked += 1
        for d in defects:
            print("CONFIRMED_DEFECT surah %s boundary %d at %.3fs level %.1f dB word %r span %.3f-%.3f" % d)
        for n in need:
            print("NEEDS_TRANSCRIPT surah %s boundary %d at %.3fs level %.1f dB (%s)" % n)
        tot_d += len(defects); tot_n += len(need); tot_s += silence
    print("\nconfirmed defects: %d | need transcript: %d | accepted in silence: %d | surahs checked: %d"
          % (tot_d, tot_n, tot_s, checked))
    return 0 if tot_d == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
