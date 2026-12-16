#!/usr/bin/env python3
"""
End the last file of a surah at the last Qur'anic word and cut the silence after it.

align_surah.py ends the recitation at the last speech frame it finds, and mp3
framing leaves a little silence behind that. The last file must stop at the last
word of the last ayah, with no dead tail.

    python3 scripts/tail_trim.py --surah 2 --audio J --text uthmani.json --out out/002
    python3 scripts/tail_trim.py --surah 2 ... --dry-run

The end is decided on the audio, not on whisper's timestamps. Whisper's end time
for a stretched madd can be seconds early: on surah 1 ayah 7 it said the last word
ended at 49.34 s while the master still carries speech at -10..-22 dB until
52.0 s, so a timestamp-anchored cut clips the madd. This script takes the last
frame above the silence threshold instead, and cuts 0.06 s after it, snapped into
the silence that follows.

If the reciter added "صدق الله العظيم" after the surah (some masters do, J does not
on surah 1), the cut moves to the gap before that phrase instead, so the phrase
never lands in a file. An-Nas is not special-cased: the script decides from the
audio it finds, so a phrase there stays if it is there.

It updates manifest.json (last file end and duration, totals, end_of_recitation)
and writes a `tail` row in report.csv with how much was cut.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

# the pack (align_surah.py, checks.py) is the directory holding scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

EDGE_PAD = 0.06
WINDOW_S = 30.0
FIELDS = ["boundary", "time", "status", "level", "tail", "head", "moved", "note"]


def pcm(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def speech_words(words, offset=0.0):
    """[(start, end, token)] with whisper's standalone numbers dropped."""
    out = []
    for w in words:
        toks = checks.normalize(w[2])
        if not toks:
            continue
        out.append((float(w[0]) + offset, float(w[1]) + offset, toks[0]))
    return out


def sadaqa_start(words):
    """Index of the first word of صدق الله العظيم near the end, or None."""
    flat = [t for _, _, t in words]
    for i in range(max(0, len(flat) - 8), len(flat)):
        if flat[i] == "صدق" and i + 1 < len(flat) and flat[i + 1] in ("الله", "لله"):
            return i
    return None


def silence_start(db, thr, lo, hi):
    """Start of the first real silent run in [lo, hi], in seconds of the window."""
    i0, i1 = max(0, int(lo * 100)), min(len(db), int(hi * 100))
    i = i0
    while i < i1:
        if db[i] < thr:
            j = i
            while j < i1 and db[j] < thr:
                j += 1
            if (j - i) >= 4:
                return i * 0.01
            i = j
        else:
            i += 1
    return None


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
    ap.add_argument("--model", default=A.DEFAULT_MODEL)
    ap.add_argument("--compute", default=A.DEFAULT_COMPUTE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    rep_path = os.path.join(args.out, "report.csv")
    if not os.path.exists(src) or not os.path.exists(man_path):
        sys.exit("missing: %s or %s" % (src, man_path))
    manifest = json.load(open(man_path, encoding="utf-8"))
    ay = manifest["ayahs"]
    last = ay[-1]

    # The window is measured on the master, not on the last file: the alignment can
    # stop at its last matched word and leave real recitation behind it (surah 22:
    # bounds[-1] 1449.645 while speech runs to 1452.39), so the tail has to look
    # past the end of the last file to see it.
    total = float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", src],
                                 capture_output=True, text=True).stdout.strip() or 0)
    w0 = max(0.0, last["end"] - WINDOW_S)
    w1 = min(total, max(manifest.get("end_of_recitation", last["end"]), last["end"]) + 3.0)
    x = pcm(src, w0, w1 - w0)
    if len(x) < 1600:
        sys.exit("surah %d: tail too short to measure" % args.surah)
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)
    k = len(db) - 1
    while k > 0 and db[k] < thr:
        k -= 1
    speech_end = w0 + k * checks.FRAME_MS / 1000.0

    wav = "/tmp/_tt_%03d.wav" % args.surah
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{w0:.3f}",
                    "-t", f"{w1 - w0:.3f}", "-i", src, "-ac", "1", "-ar", "16000", wav],
                   check=True)
    words, _ = A.transcribe(wav, args.model, args.compute, args.device)
    words = speech_words(words, w0)
    i = sadaqa_start(words)
    removed = ""
    if i is not None and i > 0:
        phrase_start = words[i][0]
        removed = " ".join(t for _, _, t in words[i:])
        gap_end = min(phrase_start, speech_end)
        g = pcm(src, max(0.0, words[i - 1][1]), max(0.2, gap_end - words[i - 1][1]))
        if len(g) >= 320:
            gdb = checks.frame_db(g)
            gthr = checks.silence_threshold(gdb)
            st = silence_start(gdb, gthr, 0.0, len(gdb) * 0.01)
            new_end = round(max(0.0, words[i - 1][1]) + (st if st is not None else EDGE_PAD), 3)
        else:
            new_end = round(words[i - 1][1] + EDGE_PAD, 3)
    else:
        new_end = round(speech_end + EDGE_PAD, 3)

    left_out = round(speech_end - last["end"], 3)
    if left_out > 1.0:
        print("  WARNING: the alignment stopped %.1fs before the last speech on the master "
              "(file ends %.3f, speech ends %.3f)" % (left_out, last["end"], speech_end), flush=True)

    if abs(new_end - last["end"]) < 0.02:
        print("surah %d: last file already ends at the last word (speech ends %.3f, file %.3f), "
              "nothing to change" % (args.surah, speech_end, last["end"]))
        return
    print("surah %d: speech ends %.3f (energy, thr %.1f dB), file ends %.3f, %s %.3fs%s"
          % (args.surah, speech_end, thr, last["end"],
             "extend" if new_end > last["end"] else "cut", abs(new_end - last["end"]),
             (" before %r" % removed) if removed else ""), flush=True)
    if args.dry_run:
        return

    d = cut_file(src, os.path.join(args.out, last["file"]), last["start"], new_end, args.bitrate)
    old_end = last["end"]
    last.update(end=round(new_end, 3), duration=round(d, 3))
    manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
    manifest["source_duration"] = round(ay[-1]["end"] - manifest.get("s0", ay[0]["start"]), 3)
    manifest["end_of_recitation"] = round(new_end, 3)
    manifest["tail_cut"] = {"from": round(old_end, 3), "to": round(new_end, 3),
                            "seconds": round(new_end - old_end, 3),
                            "kind": "extend" if new_end > old_end else "cut", "text": removed}
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    if os.path.exists(rep_path):
        rows = list(csv.DictReader(open(rep_path, newline="", encoding="utf-8")))
        fields = list(rows[0].keys()) if rows else list(FIELDS)
        rows = [r for r in rows if str(r.get("boundary")) not in ("tail", str(len(ay)))]
        if "note" not in fields:
            fields.append("note")
        row = {"boundary": str(len(ay)), "time": round(new_end, 3), "status": "TAIL_CUT",
               "level": round(float(db[k]), 1), "tail": round(new_end - speech_end, 3), "head": "",
               "moved": "%.3f -> %.3f" % (old_end, new_end),
               "note": "%s %.3fs of tail%s%s" % ("extended" if new_end > old_end else "cut",
                                                 abs(new_end - old_end),
                                                 (": " + removed) if removed else "",
                                                 (" | alignment left %.1fs of speech out"
                                                  % left_out) if left_out > 1.0 else "")}
        with open(rep_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows + [row]:
                w.writerow({k: r.get(k, "") for k in fields})

    print("surah %d: %s now %.3f -> %.3f (%.3fs), total %.3fs = last end - s0 %.3fs"
          % (args.surah, last["file"], last["start"], new_end, d,
             manifest["total_duration"], manifest["source_duration"]))


if __name__ == "__main__":
    main()
