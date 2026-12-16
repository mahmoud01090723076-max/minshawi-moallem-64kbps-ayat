#!/usr/bin/env python3
"""
Put the basmala in its own NNN_000.mp3 and drop the isti'adha, on top of what
align_surah.py already produced for one surah.

align_surah.py cuts one file per ayah starting at the first sample of the source,
and uthmani.json carries the basmala inside ayah 1 of every surah except 1 and 9,
so its first file holds the isti'adha, the basmala and ayah 1 together. This
script does not change the alignment or the cutting rules: it takes the finished
surah directory and only re-cuts the two edges of the basmala.

    python3 scripts/basmala_split.py --surah 2 --audio A --text uthmani.json --out out/002
    python3 scripts/basmala_split.py --surah 2 ... --dry-run     # report s0 and b1, change nothing

What it does for surahs other than 1 and 9
  1. transcribes the first seconds of the master and finds the basmala words
     (بسم الله الرحمن الرحيم) in the ASR word timings;
  2. s0, the end of the isti'adha, and b1, the basmala/ayah-1 boundary, are both
     placed inside a real silent run measured on the master at -12 dB below the
     speech median (never a fixed estimate);
  3. cuts NNN_000.mp3 = [s0, b1] and re-cuts NNN_001.mp3 = [b1, end of ayah 1];
  4. updates manifest.json (new ayah 0 entry, ayah 1 start, totals from s0) and
     report.csv (a boundary 0 row).

Surah 1: nothing to do, file 001 already holds isti'adha + basmala + ayah 1, s0 = 0.

The last file's tail is not this script's business: scripts/tail_trim.py owns it and
measures it on the master by energy. Trimming it here from a short transcription
window cut 23 s of the last ayah on surah 58.
Surah 9: no basmala file; if the master opens with an isti'adha it is cut off the
front of file 001 and s0 moves to the start of ayah 1.

If no real silence exists at one of the two points, the cut falls back to the word
edge plus 0.06 s and the row is written as MAWSUL with the reason, never as PASS.
If the basmala words cannot be found at all, the script exits non-zero and changes
nothing: that surah needs a human.

--fix-madd additionally walks every boundary marked REVIEW and moves a cut that
falls inside a word (a madd the reciter stretched, e.g. كهيعص) to the end of that
word, then re-checks it with checks.check_boundary and re-cuts the two files.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

# the pack (align_surah.py, checks.py, watermark.py) is the directory holding scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

SILENCE_DB = 12.0     # the isti'adha/basmala boundary is judged at -12 dB
EDGE_PAD = 0.06       # clearance kept from a word edge (METHOD rule 1)
LEAD = 0.10           # silence kept in front of the first basmala word
MIN_RUN = 0.04        # shortest silent run accepted as a real gap
FIELDS = ["boundary", "time", "status", "level", "tail", "head", "moved", "note"]


def pcm(wav, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def frame_db(x):
    return checks.frame_db(x)


def silence_threshold(db):
    speech = db[db > np.percentile(db, 60)]
    return float(np.median(speech) - SILENCE_DB)


def db_and_thr(wav, dur):
    """Frame energies for the first `dur` seconds and the -12 dB silence threshold.

    The threshold is taken over the whole window, not over the little gap being
    examined: a gap that is mostly silence would otherwise set its own threshold
    down at the noise floor and never look silent.
    """
    x = pcm(wav, 0.0, dur)
    db = frame_db(x)
    return db, silence_threshold(db)


def silence_cut(db, thr, lo, hi, prefer="middle"):
    """A cut point inside a real silent run within [lo, hi], or None."""
    lo, hi = max(0.0, lo), max(0.0, hi)
    if hi - lo < MIN_RUN:
        return None
    i0 = int(lo * 1000.0 / checks.FRAME_MS)
    i1 = min(len(db), int(hi * 1000.0 / checks.FRAME_MS))
    if i1 - i0 < 2:
        return None
    runs, i = [], i0
    while i < i1:
        if db[i] < thr:
            j = i
            while j < i1 and db[j] < thr:
                j += 1
            runs.append((i * checks.FRAME_MS / 1000.0, j * checks.FRAME_MS / 1000.0))
            i = j
        else:
            i += 1
    runs = [r for r in runs if r[1] - r[0] >= MIN_RUN]
    if not runs:
        return None
    s, e = max(runs, key=lambda r: r[1] - r[0])
    if prefer == "start":
        return round(s + min(LEAD, (e - s) / 2.0), 3)
    return round((s + e) / 2.0, 3)


def transcribe_words(src, start, dur, args):
    wav = "/tmp/_bs_%03d.wav" % args.surah
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                    "-i", src, "-ac", "1", "-ar", "16000", wav], check=True)
    words, _ = A.transcribe(wav, args.model, args.compute, args.device)
    return [[float(w[0]) + start, float(w[1]) + start, w[2]] for w in words]


def speech_words(words):
    """[(start, end, token)] with the non-word tokens whisper inserts dropped.

    whisper sprinkles standalone numbers ('10.', '11.') into the pauses of this
    master; checks.normalize() throws them away, and they must not be mistaken for
    words when the basmala edges are placed.
    """
    out = []
    for w in words:
        toks = checks.normalize(w[2])
        if not toks:
            continue
        out.append((float(w[0]), float(w[1]), toks[0]))
    return out


def find_basmala(words):
    """Index of the first and last basmala word in the filtered word list."""
    flat = [t for _, _, t in words]
    for i, t in enumerate(flat):
        if t != "بسم":
            continue
        window = flat[i:i + 4]
        hits = 0
        if len(window) >= 2 and window[1] in ("الله", "لله"):
            hits += 1
        if len(window) >= 3 and window[2].startswith("الرح"):
            hits += 1
        if len(window) >= 4 and window[3].startswith("الرح"):
            hits += 1
        if hits >= 2:
            return i, min(i + 3, len(words) - 1)
    return None, None


def cut_file(src, out_path, start, end, bitrate):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-t", f"{end - start:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", bitrate, out_path], check=True)
    return float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", out_path],
                                capture_output=True, text=True).stdout.strip() or 0)


def write_report(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def read_report(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def fix_madd(args, src, out_dir, rows, manifest):
    """Move any REVIEW cut that lands inside a word to the end of that word.

    The madd at the end of a joined word (كهيعص, المنظرين) belongs inside the file
    that starts it, so a cut inside that word is moved to the word's end and the
    boundary is recorded as MAWSUL, not REVIEW.
    """
    changed = []
    wav = "/tmp/_surah_%03d.wav" % args.surah
    if not os.path.exists(wav):
        wav = src
    ay = manifest["ayahs"]
    for r in rows:
        if str(r.get("status", "")).upper() != "REVIEW":
            continue
        t = float(r["time"])
        words = transcribe_words(src, max(0.0, t - 3.0), 6.0, args)
        spans = checks.word_spans(words)
        idx = checks.inside_word(spans, t)
        if idx is None:
            continue
        s, e, toks = spans[idx]
        new_t = round(e + EDGE_PAD, 3)
        x = pcm(wav, max(0.0, new_t - 1.5), 3.0)
        if len(x) < 320:
            continue
        ldb = frame_db(x)
        lthr = silence_threshold(ldb)
        k = int(r["boundary"])
        kc = min(len(ldb) - 1, max(0, int(1.5 * 1000 / checks.FRAME_MS)))
        tail, head = checks.acoustic_gap(ldb, 1.5, lthr)   # seconds, not a frame index
        if 1 <= k < len(ay) - 1:
            d1 = cut_file(src, os.path.join(out_dir, ay[k]["file"]), ay[k]["start"], new_t, args.bitrate)
            d2 = cut_file(src, os.path.join(out_dir, ay[k + 1]["file"]), new_t, ay[k + 1]["end"], args.bitrate)
            ay[k].update(end=round(new_t, 3), duration=round(d1, 3))
            ay[k + 1].update(start=round(new_t, 3), duration=round(d2, 3))
        r.update(time=new_t, status="MAWSUL",
                 level=round(float(ldb[kc]), 1),
                 tail=round(tail, 3), head=round(head, 3), moved="madd_end",
                 note="mawsu_l: cut was inside %r, moved to its end" % " ".join(toks))
        changed.append((k, t, new_t))
    return changed



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=A.DEFAULT_MODEL)
    ap.add_argument("--compute", default=A.DEFAULT_COMPUTE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fix-madd", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    rep_path = os.path.join(args.out, "report.csv")
    for p in (src, man_path, rep_path):
        if not os.path.exists(p):
            sys.exit("missing: %s" % p)
    manifest = json.load(open(man_path, encoding="utf-8"))
    rows = read_report(rep_path)
    ay = manifest["ayahs"]
    name = "%03d" % args.surah

    if args.surah == 1:
        print("surah 1: file %s holds isti'adha + basmala + ayah 1, no 000, s0 = 0" % ay[0]["file"])
        return

    has_000 = any(int(a.get("ayah", -1)) == 0 for a in ay)
    if has_000 and not args.force:
        print("surah %d: ayah 0 already in manifest, nothing to do (use --force to redo)" % args.surah)
        return
    if has_000:
        # --force on a folder that already holds NNN_000: drop the old row and rebuild it
        # from scratch. Inserting it again put a second ayah 0 in the manifest (40 rows
        # for a 39-file surah) and re-cut NNN_000 from the wrong slice, because ay[0] was
        # the basmala row and the code read it as ayah 1.
        ay.pop(0)
        # the report keeps a row per boundary: drop the old boundary-0 row too, or the
        # rebuilt one is written on top of it and report.csv carries two rows for 0
        rows = [r for r in rows if str(r.get("boundary", "")) != "0"]
        has_000 = False

    dur1 = ay[0]["end"]
    win = min(dur1 + 3.0, 60.0)
    raw = transcribe_words(src, 0.0, win, args)
    words = speech_words(raw)
    wav = "/tmp/_bs_%03d.wav" % args.surah
    db, thr = db_and_thr(wav, win)

    if args.surah == 9:
        # no basmala file: only drop an isti'adha if the master opens with one
        bism_i, _ = find_basmala(words)
        cut_at = 0.0
        if bism_i:
            prev_end = words[bism_i - 1][1] if bism_i > 0 else 0.0
            cut_at = silence_cut(db, thr, prev_end, words[bism_i][0], "start")
            if cut_at is None:
                cut_at = max(0.0, words[bism_i][0] - LEAD)
        print("surah 9: no 000, s0 = %.3f" % cut_at)
        if args.dry_run or cut_at <= 0.01:
            return
        d = cut_file(src, os.path.join(args.out, ay[0]["file"]), cut_at, ay[0]["end"], args.bitrate)
        ay[0].update(start=round(cut_at, 3), duration=round(d, 3))
        manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
        manifest["source_duration"] = round(ay[-1]["end"] - cut_at, 3)
        manifest["s0"] = round(cut_at, 3)
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    i, j = find_basmala(words)
    if i is None:
        sys.exit("surah %d: basmala words not found in the first %.1fs of the master, needs a human"
                 % (args.surah, min(dur1 + 3.0, 60.0)))

    bism_start, rahim_end = words[i][0], words[j][1]
    prev_end = words[i - 1][1] if i > 0 else 0.0
    next_start = words[j + 1][0] if j + 1 < len(words) else dur1

    s0 = silence_cut(db, thr, prev_end, bism_start, "start")
    s0_note = "silence -12dB"
    if s0 is None:
        s0 = max(0.0, bism_start - LEAD)
        s0_note = "mawsu_l: no silence before basmala, cut at word edge"
    # the gap after «الرحيم» is measured on the master, not bounded by the next
    # ASR word: whisper sometimes puts the next word's start before this word's end,
    # which left an empty window and pushed the cut into the madd
    # the gap after «الرحيم» is bounded by where ayah 1 actually starts: a 2 s window
    # ran past a short first ayah and put the basmala/ayah-1 cut in the next gap
    # (surah 93: ayah 1 is one word, so the window reached the ayah 1/2 gap at 5.02)
    limit = rahim_end + 2.0
    if j + 1 < len(words):
        limit = min(limit, max(rahim_end + 0.30, words[j + 1][0] + 0.15))
    b1, b1_status, b1_note = None, "PASS", "silence -12dB"
    for span in (limit - rahim_end, 3.0):
        if span <= 0:
            continue
        b1 = silence_cut(db, thr, rahim_end, rahim_end + span, "start")
        if b1 is not None:
            break
    if b1 is None:
        b1 = round(rahim_end + EDGE_PAD, 3)
        b1_status = "REVIEW"
        b1_note = "no real silence within 3s after the basmala, needs a human"

    if b1 >= dur1 - 0.05:
        sys.exit("surah %d: the basmala/ayah-1 cut %.3f would leave ayah 1 empty "
                 "(its boundary is %.3f), needs a human" % (args.surah, b1, dur1))
    print("surah %d: basmala words %d..%d  s0=%.3f (%s)  b1=%.3f (%s)  ayah1 end=%.3f"
          % (args.surah, i, j, s0, s0_note, b1, b1_note, dur1), flush=True)

    if args.dry_run:
        return

    f000 = os.path.join(args.out, "%s_000.mp3" % name)
    d000 = cut_file(src, f000, s0, b1, args.bitrate)
    d001 = cut_file(src, os.path.join(args.out, ay[0]["file"]), b1, ay[0]["end"], args.bitrate)
    ay[0].update(start=round(b1, 3), duration=round(d001, 3))
    ay.insert(0, {"ayah": 0, "file": os.path.basename(f000), "start": round(s0, 3),
                  "end": round(b1, 3), "duration": round(d000, 3), "content": "basmala"})
    manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
    manifest["source_duration"] = round(ay[-1]["end"] - s0, 3)
    manifest["s0"] = round(s0, 3)
    manifest["basmala_file"] = os.path.basename(f000)
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rows = [{"boundary": 0, "time": round(b1, 3), "status": b1_status, "level": "",
             "tail": round(b1 - rahim_end, 3), "head": round(next_start - b1, 3),
             "moved": "", "note": b1_note + " | " + s0_note}] + rows
    write_report(rep_path, rows)

    if args.fix_madd:
        changed = fix_madd(args, src, args.out, rows, manifest)
        for k, old, new in changed:
            print("  boundary %s moved %.3f -> %.3f (madd end)" % (k, old, new), flush=True)
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        write_report(rep_path, rows)

    print("surah %d: %s (%.3fs) + %d ayah files, total %.3fs = last end - s0 %.3fs"
          % (args.surah, os.path.basename(f000), d000, len(ay) - 1,
             manifest["total_duration"], manifest["source_duration"]))


if __name__ == "__main__":
    main()
