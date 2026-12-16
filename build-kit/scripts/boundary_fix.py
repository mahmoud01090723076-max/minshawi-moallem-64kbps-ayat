#!/usr/bin/env python3
"""
Re-place the boundaries of an already built surah, without transcribing it again.

align_surah.py writes words.json (the ASR words with their spans) next to the cut
files. With that file this script re-runs the alignment and the boundary rule and
re-cuts only the files whose edges move, so a surah built before a boundary fix
does not have to be rebuilt from the audio.

The rule is the one in align_surah.place_boundary: a cut may only sit between the
last word of the ayah before and the first word of the ayah after, the widest
silence inside that stretch wins, and with no silence the boundary is MAWSUL.

    python3 scripts/boundary_fix.py --surah 88 --audio J --text uthmani.json --out out/088
    python3 scripts/boundary_fix.py --surah 88 ... --dry-run

Run it after align_surah.py, before basmala_split.py and round_trip_check.py.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks


MAX_AUTO_MOVE = 3.0   # seconds: bigger moves are handed back as REVIEW, never applied


def cut_file(src, out_path, start, end, bitrate):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-t", f"{end - start:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", bitrate, out_path], check=True)
    return float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", out_path],
                                capture_output=True, text=True).stdout.strip() or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    words_path = os.path.join(args.out, "words.json")
    rep_path = os.path.join(args.out, "report.csv")
    for p in (src, man_path, words_path):
        if not os.path.exists(p):
            sys.exit("missing: %s (words.json comes from align_surah.py)" % p)

    manifest = json.load(open(man_path, encoding="utf-8"))
    ay = manifest["ayahs"]
    # The basmala file can already be split out. Boundary k is then the end of
    # file k, which with the basmala in place is ay[k] and ay[k+1]; without it,
    # ay[k-1] and ay[k]. The words either side are the same pair in both layouts,
    # so only the two files that get re-cut move with the offset.
    offset = 1 if int(ay[0].get("ayah", 1)) == 0 else 0
    if offset:
        print("surah %d: basmala already split out; boundary 0 kept, ayah boundaries re-placed"
              % args.surah, flush=True)
    words = json.load(open(words_path, encoding="utf-8"))["words"]
    ayahs, _ = A.load_text(args.text, args.surah)

    verse_tokens, verse_owner = [], []
    for vi, text in enumerate(ayahs):
        toks = checks.normalize(text)
        verse_tokens += toks
        verse_owner += [vi] * len(toks)
    bounds, first, last = A.build_boundaries(words, verse_tokens, verse_owner)

    x = checks.decode_pcm(src)
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)

    rows = []
    if os.path.exists(rep_path):
        rows = list(csv.DictReader(open(rep_path, newline="", encoding="utf-8")))
    by_boundary = {str(r.get("boundary")): r for r in rows}

    # Rebuild every edge from words.json instead of patching the manifest: after a
    # gap repair the old manifest can hold a 0.4 s ayah next to a 49 s one, and mixing
    # new boundaries with those stale starts produced a negative duration for ffmpeg.
    # edges[i] is the edge before file i: boundary k is then edges[k + offset].
    # With the basmala file in place, boundary 0 is its own edge and is kept; every
    # later boundary k still sits between the same two ayat, ay[k] and ay[k+1].
    edges = [round(float(ay[0]["start"]), 3)] if offset else [round(float(words[0][0]), 3)]
    statuses = {}
    if offset:
        edges.append(round(float(ay[0]["end"]), 3))
    for k in range(1, len(ay) - offset):
        if (k - 1) in last and k in first:
            lo = words[last[k - 1]][1]
            hi = words[first[k]][0]
        else:
            lo = hi = bounds[k]
        t, status, detail = A.place_boundary(db, thr, lo, hi)
        edges.append(t)
        statuses[k] = status
    edges.append(round(float(words[-1][1]), 3))
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 0.05)

    # Pinned boundaries: a hand-chosen cut in <out>/pinned_boundaries.json wins over
    # the automatic placement, and every re-run reproduces it exactly.
    pin_path = os.path.join(args.out, "pinned_boundaries.json")
    pins = {}
    if os.path.exists(pin_path):
        pins = json.load(open(pin_path, encoding="utf-8"))
    for key in sorted(pins, key=int):
        k = int(key)
        j = k + offset
        if not (1 <= k and j < len(edges) - 1):
            sys.exit("surah %d: pinned boundary %d is out of range" % (args.surah, k))
        t = round(float(pins[key]["time"]), 3)
        if not (edges[j - 1] + 0.05 <= t <= edges[j + 1] - 0.05):
            sys.exit("surah %d: pinned boundary %d at %.3f breaks the edge order (%.3f..%.3f)"
                     % (args.surah, k, t, edges[j - 1], edges[j + 1]))
        edges[j] = t
        statuses[k] = str(pins[key].get("status", "PINNED"))
    if pins:
        print("surah %d: %d pinned boundary(ies) from pinned_boundaries.json"
              % (args.surah, len(pins)), flush=True)

    for i in range(len(ay)):
        if edges[i + 1] - edges[i] <= 0.02:
            sys.exit("surah %d: ayah %d would be %.3fs long (edges %.3f-%.3f), refusing"
                     % (args.surah, i + 1, edges[i + 1] - edges[i], edges[i], edges[i + 1]))

    moved = 0
    review = 0
    for k in range(1, len(ay) - offset):
        t = edges[k + offset]
        old = ay[k + offset]["start"]
        status = statuses.get(k, "PASS")
        if abs(t - old) < 0.005:
            if str(k) in pins:
                row = by_boundary.get(str(k))
                if row is not None:
                    row.update(time=t, status=str(pins[str(k)].get("status", "PINNED")), moved="boundary_fix",
                               note=pins[str(k)].get("reason", "pinned"))
            continue
        if abs(t - old) > MAX_AUTO_MOVE and str(k) not in pins:
            # A big move can be right (042/45 moved 23.7 s because a long ASR hole
            # swallowed the start of the next ayah and the files proved it), but it
            # must never happen without a human reading the evidence. Leave the cut
            # where it is and hand the boundary back as REVIEW.
            row = by_boundary.get(str(k))
            if row is not None:
                row.update(time=round(old, 3), status="REVIEW", moved="boundary_fix",
                           note="moved %.1f s, over the %.0f s cap: %.3f -> %.3f, needs review"
                                % (abs(t - old), MAX_AUTO_MOVE, old, t))
            print("  boundary %d REVIEW: would move %.1f s (%.3f -> %.3f), over the cap"
                  % (k, abs(t - old), old, t), flush=True)
            review += 1
            continue
        print("  boundary %d %.3f -> %.3f (%s)" % (k, old, t, status), flush=True)
        moved += 1
        if args.dry_run:
            continue
        d0 = cut_file(src, os.path.join(args.out, ay[k + offset - 1]["file"]),
                      edges[k + offset - 1], t, args.bitrate)
        d1 = cut_file(src, os.path.join(args.out, ay[k + offset]["file"]), t,
                      edges[k + offset + 1], args.bitrate)
        ay[k + offset - 1].update(end=round(t, 3), duration=round(d0, 3))
        ay[k + offset].update(start=round(t, 3), duration=round(d1, 3))
        row = by_boundary.get(str(k))
        if row is not None:
            row.update(time=t, status=status, moved="boundary_fix")
            if "note" in row:
                row["note"] = (pins[str(k)].get("reason", "pinned")
                               if str(k) in pins else "edges rebuilt from words.json")

    if args.dry_run:
        print("surah %d: %d boundary(ies) would move" % (args.surah, moved))
        return
    if not moved:
        print("surah %d: every boundary already sits between its two words" % args.surah)
        return

    manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
    manifest["source_duration"] = round(ay[-1]["end"] - ay[0]["start"], 3)
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if rows:
        with open(rep_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    print("surah %d: %d boundary(ies) moved, %d over the %.0f s cap left as REVIEW,"
          " total %.3fs = last end - start %.3fs"
          % (args.surah, moved, review, MAX_AUTO_MOVE, manifest["total_duration"],
             manifest["source_duration"]))


if __name__ == "__main__":
    main()
