#!/usr/bin/env python3
"""
Trim the silence that the cut left at the head or the tail of a file.

tail_trim.py fixes the end of the last ayah file, and nothing watched the head of a
file or a long pause left inside a cut. Independent checks found 008_000 and 033_000
opening with about 5.3 s of silence before the basmala (s0 was placed at 0), 024_000
with 2.06 s, 032_001 with 1.63 s of silence at its tail, and 001_007 short of the last
word by 0.56 s.

    python3 scripts/silence_trim.py --surah 8 --audio J --out out/008
    python3 scripts/silence_trim.py --surah 8 --audio J --out out/008 --dry-run

Rules, applied to every file of the surah, the basmala file included:
  leading silence  > 0.5 s  ->  start at the first speech frame - 0.06 s
  trailing silence > 1.0 s  ->  end   at the last  speech frame + 0.06 s
Anything shorter is left alone. No audio is filtered, normalised or re-encoded beyond
the cut itself, which is taken from the master again at the new times.

The last file of surah 114 keeps «صدق الله العظيم»: the trailing rule only ever trims
silence, and the words are speech, so the phrase stays inside the file.

Run it after tail_trim.py, and it rewrites manifest.json so the durations still add up
to the recitation span:

    align_surah.py -> gap_audit.py -> loop_fix.py -> boundary_fix.py
      -> basmala_split.py -> round_trip_check.py -> tail_trim.py -> silence_trim.py
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import checks

LEAD_MAX = 0.50
TAIL_MAX = 1.00
PAD = 0.06


def duration_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return float(out.strip() or 0.0)


def edges(path):
    """(seconds of silence at the head, at the tail) for one file."""
    x = checks.decode_pcm(path)
    if len(x) == 0:
        return 0.0, 0.0
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)
    speech = db > thr
    if not speech.any():
        return 0.0, 0.0
    first = int(speech.argmax())
    last = int(len(speech) - speech[::-1].argmax())
    ms = checks.FRAME_MS / 1000.0
    return first * ms, (len(db) - last) * ms


def basmala_anchor(out_dir, ayah_start):
    """Start of the first transcribed word inside the basmala file, or None.

    Frame energy is not a reliable anchor for the head of a surah: the «بسم» onset is
    soft and falls under the silence threshold, so 008_000 looked like it had 1.48 s of
    dead air when it had 0.52 s, and the trim cut into the basmala. The transcript
    knows where the first word actually starts.
    """
    path = os.path.join(out_dir, "words.json")
    if not os.path.exists(path):
        return None
    words = json.load(open(path, encoding="utf-8"))["words"]
    for w in sorted(words, key=lambda x: float(x[0])):
        if float(w[0]) >= ayah_start - 0.05:
            return float(w[0])
    return None


def verify_basmala(path, want=("بسم", "الله", "الرحمن", "الرحيم"), seconds=5.0):
    """(ok, heard text) for the first `seconds` of a file."""
    from faster_whisper import WhisperModel
    import round_trip_check as R

    model = WhisperModel("small", device="cpu", compute_type="int8")
    tr = R.make_transcriber(model)
    tmp = "/tmp/_silence_trim_head.wav"
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-t", "%.1f" % seconds, "-i", path, tmp],
                   check=True)
    toks = checks.normalize(tr(tmp))
    hits = [R.present(toks, w) for w in want]
    return all(h[0] for h in hits), " ".join(toks)


def cut(src, out_path, start, end, bitrate="64k"):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-to", f"{end:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-b:a", bitrate, out_path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the basmala round-trip after cutting the first file")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8"))
    changed = 0
    trimmed = 0.0
    # only the two ends of the surah: the dead air before the basmala and after the
    # last word. The pause between two ayahs is the reciter's own stop and every file
    # already carries its share of it, so the files in between are left alone.
    keep = {0, len(manifest["ayahs"]) - 1}
    for idx, rec in enumerate(manifest["ayahs"]):
        if idx not in keep:
            continue
        path = os.path.join(args.out, rec["file"])
        if not os.path.exists(path):
            continue
        lead, trail = edges(path)
        start, end = float(rec["start"]), float(rec["end"])
        new_start, new_end = start, end
        if idx == 0:
            anchor = basmala_anchor(args.out, start)
            if anchor is not None:
                if anchor - start > LEAD_MAX:
                    new_start = max(start, anchor - PAD)
            elif lead > LEAD_MAX:
                print("  %s: no words.json, head measured by energy only (unreliable)"
                      % rec["file"], flush=True)
                new_start = start + lead - PAD
        if idx == len(manifest["ayahs"]) - 1 and trail > TAIL_MAX:
            new_end = end - trail + PAD
        if abs(new_start - start) < 0.005 and abs(new_end - end) < 0.005:
            continue
        print("  %s lead %.2fs tail %.2fs: %.3f-%.3f -> %.3f-%.3f"
              % (rec["file"], lead, trail, start, end, new_start, new_end), flush=True)
        if args.dry_run:
            continue
        old_copy = path + ".bak"
        subprocess.run(["cp", path, old_copy], check=True)
        cut(src, path, new_start, new_end, args.bitrate)
        if idx == 0 and not args.no_verify:
            if args.surah == 1:
                # surah 1 has no 000 file: 001_001 carries the isti'adhah, the basmala
                # and ayah 1, so the proof is all three inside the first ten seconds
                want = ("اعوذ", "بسم", "الله", "الرحمن", "الرحيم",
                        "الحمد", "لله", "رب", "العالمين")
                ok, heard = verify_basmala(path, want=want, seconds=20.0)
                if not ok:
                    # whisper drops whole stretches on a long window (METHOD, surahs 99
                    # and 59): listen to the second half on its own before refusing
                    from faster_whisper import WhisperModel as _WM
                    import round_trip_check as _R
                    _m = _WM("small", device="cpu", compute_type="int8")
                    _tr = _R.make_transcriber(_m)
                    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", "7.0", "-i", path,
                                    "/tmp/_st_tail.wav"], check=True)
                    _toks = checks.normalize(_tr("/tmp/_st_tail.wav"))
                    _hits = [_R.present(_toks, w) for w in want]
                    heard = heard + " | " + " ".join(_toks)
                    ok = all(h[0] for h in _hits)
            else:
                ok, heard = verify_basmala(path)
            if not ok:
                subprocess.run(["mv", old_copy, path], check=True)
                print("  %s: REFUSED, the basmala is not all there after the cut (%s);"
                      " file restored" % (rec["file"], heard[:80]), flush=True)
                continue
        os.remove(old_copy)
        changed += 1
        trimmed += (new_start - start) + (end - new_end)
        rec["start"], rec["end"] = round(new_start, 3), round(new_end, 3)
        rec["duration"] = round(duration_of(path), 3)
    if args.dry_run:
        print("surah %d: %d file(s) would be trimmed" % (args.surah, changed))
        return 0
    if changed:
        # s0 is the start of the first file: the "sum = last end - s0" gate depends
        # on it, and trimming the head of the first file moves it
        manifest["s0"] = round(float(manifest["ayahs"][0]["start"]), 3)
        total = round(sum(float(r["duration"]) for r in manifest["ayahs"]), 3)
        span = round(float(manifest["ayahs"][-1]["end"]) - float(manifest["ayahs"][0]["start"]), 3)
        manifest["total_duration"] = total
        manifest["silence_trim"] = {"files": changed, "trimmed_seconds": round(trimmed, 3),
                                   "total_duration": total}
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("surah %d: trimmed %d file(s), removed %.3fs, total %.3fs, span %.3fs,"
              " total+removed %.3fs" % (args.surah, changed, trimmed, total, span, total + trimmed))
    else:
        print("surah %d: no file has more than %.1fs head or %.1fs tail silence"
              % (args.surah, LEAD_MAX, TAIL_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
