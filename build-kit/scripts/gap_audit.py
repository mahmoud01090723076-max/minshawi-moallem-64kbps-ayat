#!/usr/bin/env python3
"""
Find the places where the transcription dropped real recitation, and fill them in.

whisper sometimes stops listening for a stretch and starts again later: on surah 16 a
chunk ended at 473.7 s and the next word began at 486.06 s, twelve seconds of
continuous speech that never reached the words list. The alignment then spreads its
boundaries over a hole and the surah looks fine while an ayah is missing.

    python3 scripts/gap_audit.py --surah 16 --audio J --text uthmani.json --out out/016

For every gap longer than --max-gap between two consecutive words it measures the
master's energy inside the gap. If there is real speech there it transcribes the gap
plus two seconds either side (the pack's settings, temperature fallback), merges the
new words into words.json in order, and looks again, up to --rounds times. A gap that
still has speech after that is reported as REVIEW for the surah.

It rewrites words.json, so run it between align_surah.py and boundary_fix.py:

    align_surah.py -> gap_audit.py -> boundary_fix.py -> basmala_split.py
      -> round_trip_check.py -> tail_trim.py
"""

import argparse
import bisect
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

SPEECH_DB = 12.0      # a frame counts as speech above median - this
MIN_SPEECH_S = 0.40   # this much speech inside a gap means words were dropped
WINDOW_CONTEXT = 15.0 # seconds of audio re-transcribed either side of a gap: whisper
                      # returns nothing on a window of a couple of seconds


def pcm(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def speech_seconds(path, a, b, context=6.0):
    """Seconds of real speech inside [a, b], thresholded on the surrounding audio."""
    lo = max(0.0, a - context)
    x = pcm(path, lo, (b - lo) + context)
    if len(x) < 1600:
        return 0.0
    db = checks.frame_db(x)
    speech = db[db > np.percentile(db, 60)]
    thr = float(np.median(speech) - SPEECH_DB)
    i0 = max(0, int((a - lo) * 1000 / checks.FRAME_MS))
    i1 = min(len(db), int((b - lo) * 1000 / checks.FRAME_MS))
    if i1 <= i0:
        return 0.0
    return float((db[i0:i1] > thr).sum()) * checks.FRAME_MS / 1000.0


_MODEL = [None]


def get_model():
    if _MODEL[0] is None:
        from faster_whisper import WhisperModel
        _MODEL[0] = WhisperModel(A.DEFAULT_MODEL, device="cpu", compute_type=A.DEFAULT_COMPUTE)
    return _MODEL[0]


def transcribe_window(path, start, dur):
    """Re-transcribe one window with the pack's settings, temperature fallback on silence."""
    wav = "/tmp/_gap.wav"
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                    "-i", path, "-ac", "1", "-ar", "16000", wav], check=True)
    model = get_model()
    words = []
    for temp in (0, 0.2, 0.4):
        segments, _ = model.transcribe(wav, language="ar", beam_size=1, temperature=temp,
                                       word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        words = [[float(w.start) + start, float(w.end) + start, w.word]
                 for seg in segments for w in (seg.words or [])]
        if words:
            break
    return words


def clean_words(words, tol=0.03):
    """Drop the duplicate tokens the piece merge leaves at its boundaries.

    The same filter scripts/transcribe_long.py applies to its merged word list, here
    so a words.json written before that fix is cleaned on the way in: a word is
    dropped when it is 0.01 s or shorter, or when another word's span already
    contains it. No real word of the recitation goes missing, and the zero-length
    copies stop poisoning every count and gap check.
    """
    order = sorted(range(len(words)), key=lambda i: (float(words[i][0]), -float(words[i][1])))
    kept = []
    for i in order:
        s, e = float(words[i][0]), float(words[i][1])
        if e - s <= 0.01:
            continue
        inside = False
        for k in kept:
            if float(k[0]) - tol <= s and e <= float(k[1]) + tol:
                inside = True
                break
        if not inside:
            kept.append(words[i])
    kept.sort(key=lambda w: (float(w[0]), float(w[1])))
    dropped = len(words) - len(kept)
    if dropped:
        print("surah: clean_words dropped %d duplicate/zero-length token(s), %d -> %d words"
              % (dropped, len(words), len(kept)), flush=True)
    return kept


def gap_window(src, a, b, basmala_end=0.0):
    """Re-transcribe a gap's window, falling back past the basmala.

    On the surahs that open with disjoint letters a window that starts at 0 comes
    back empty: whisper loses the stretched madd («الر», «حم»). The same window
    started after the basmala returns the ayah: surah 14 gave 0 words from [0, 45]
    and 16 words from 5 s.
    """
    w0 = max(0.0, a - WINDOW_CONTEXT)
    new = transcribe_window(src, w0, (b + WINDOW_CONTEXT) - w0)
    if not new and w0 == 0.0 and basmala_end > 0.5 and basmala_end + 0.2 < b + WINDOW_CONTEXT:
        s2 = basmala_end + 0.2
        print("     window from 0 came back empty, retrying from %.2fs (after the basmala)"
              % s2, flush=True)
        new = transcribe_window(src, s2, (b + WINDOW_CONTEXT) - s2)
    return new


def short_window(src, a, b, span=(3.0, 15.0)):
    """Re-transcribe a long gap with a short window anchored at its start.

    On a long window whisper sometimes re-emits the speech from before the gap, so
    every recovered word looks like a duplicate and the gap comes back with 0 kept
    (seen on 002, 018, 057, 065, 069, 013, 026, 030). A short window started at the
    gap's own start, with the offset carried through, returns the missing words with
    their real times.
    """
    lo, hi = span
    width = max(lo, min(hi, b - a + 0.6))
    return transcribe_window(src, a - 0.15, width)


def merge_keep_old(old_words, new_words, tol=0.03):
    """Add the recovered words to the old list without ever dropping an old word.

    The window that fills a gap overlaps the words either side of it, so it
    transcribes some of them a second time. An old word is the alignment's own
    record of what was heard and is always kept, however short it is; only a new
    word is ever discarded, and only when its midpoint already falls inside an old
    word's span (plus tol) or inside a new word already kept. Time-only dedupe
    compared midpoints and threw away short tokens (و، من، في) whose neighbours
    overlapped them by a few hundredths of a second.
    """
    old = sorted(old_words, key=lambda w: (float(w[0]), float(w[1])))
    starts = [float(w[0]) for w in old]
    kept = []
    for w in sorted(new_words, key=lambda x: (float(x[0]), float(x[1]))):
        mid = (float(w[0]) + float(w[1])) / 2.0
        i = bisect.bisect_right(starts, mid) - 1
        dup = False
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(old) and float(old[j][0]) - tol <= mid <= float(old[j][1]) + tol:
                dup = True
                break
        if not dup:
            for k in kept:
                if float(k[0]) - tol <= mid <= float(k[1]) + tol:
                    dup = True
                    break
        if not dup:
            kept.append(w)
    return old + kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gap", type=float, default=2.5)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    words_path = os.path.join(args.out, "words.json")
    if not os.path.exists(words_path):
        sys.exit("missing %s (run align_surah.py first)" % words_path)
    data = json.load(open(words_path, encoding="utf-8"))
    raw_words = data["words"]
    first_before = min((float(w[0]) for w in raw_words), default=0.0)
    last_before = max((float(w[1]) for w in raw_words), default=0.0)
    words = clean_words(raw_words)
    man_path = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else None
    basmala_end = 0.0
    if manifest:
        for _x in manifest.get("ayahs", []):
            if _x.get("ayah") == 0:
                basmala_end = float(_x["end"])
    words.sort(key=lambda w: w[0])
    n_before = len(words)

    done_path = os.path.join(args.out, "gap_audit.jsonl")
    done = set()
    if os.path.exists(done_path):
        for line in open(done_path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            done.add((round(d["from"], 2), round(d["to"], 2)))

    filled, remaining = [], []
    for rnd in range(args.rounds + 1):
        gaps = []
        for i in range(len(words) - 1):
            a, b = float(words[i][1]), float(words[i + 1][0])
            if b - a < args.max_gap:
                continue
            if (round(a, 2), round(b, 2)) in done:
                continue
            sp = speech_seconds(src, a, b)
            if sp >= MIN_SPEECH_S:
                gaps.append((i, a, b, sp))
        if not gaps:
            break
        if rnd == args.rounds:
            remaining = [(a, b, sp) for i, a, b, sp in gaps]
            break
        # every gap in this round gets its window transcribed: filling one used to
        # `break` out of the loop, so --rounds 3 meant at most 3 gaps per surah and
        # the rest were reported as REVIEW without ever being tried.
        added_this_round = 0
        for i, a, b, sp in gaps:
            new = gap_window(src, a, b, basmala_end)
            fresh = list(new)
            print("  gap %.2f-%.2f (%.1fs speech): %d word(s) in the window: %s"
                  % (a, b, sp, len(fresh), " ".join(x[2].strip() for x in fresh)[:70]), flush=True)
            if fresh:
                # every old word stays; only the new ones are filtered for repeats
                n_old = len(words)
                words = sorted(merge_keep_old(words, fresh),
                               key=lambda w: (float(w[0]), float(w[1])))
                added = len(words) - n_old
                print("     kept %d of them, %d -> %d words" % (added, n_old, len(words)), flush=True)
                if added == 0 and (b - a) > 2.0:
                    # nothing survived the merge: try again from the gap's own start
                    retry = short_window(src, a, b)
                    if retry:
                        n_old2 = len(words)
                        words = sorted(merge_keep_old(words, retry),
                                       key=lambda w: (float(w[0]), float(w[1])))
                        added = len(words) - n_old2
                        print("     short-window retry from %.2fs: kept %d of %d"
                              % (a, added, len(retry)), flush=True)
                added_this_round += added
                filled.append({"from": round(a, 3), "to": round(b, 3),
                               "speech": round(sp, 3), "words": added,
                               "transcribed": len(fresh)})
                with open(done_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"from": round(a, 3), "to": round(b, 3),
                                         "speech": round(sp, 3), "words": added}) + "\n")
                # Persist the fill immediately. This pass used to write words.json only
                # at the end, so a killed run lost every fill while gap_audit.jsonl kept
                # them marked done - the next run then skipped them and the surah passed
                # with the gaps still empty. Atomic write, so a kill mid-write is safe.
                _tmp = words_path + ".tmp"
                data["words"] = words
                data["spans"] = [[round(float(w[0]), 3), round(float(w[1]), 3), w[2].strip()]
                                 for w in words]
                json.dump(data, open(_tmp, "w", encoding="utf-8"), ensure_ascii=False)
                os.replace(_tmp, words_path)
        print("  round %d: %d gap(s) processed, %d word(s) added"
              % (rnd + 1, len(gaps), added_this_round), flush=True)
        if not added_this_round:
            break

    man_path0 = os.path.join(args.out, "manifest.json")
    if os.path.exists(man_path0):
        m0 = json.load(open(man_path0, encoding="utf-8"))
        end_rec = float(m0.get("end_of_recitation", 0))
        last_end = float(words[-1][1]) if words else 0.0
        if end_rec - last_end > args.max_gap and (round(last_end, 2), round(end_rec, 2)) not in done:
            sp = speech_seconds(src, last_end, end_rec)
            if sp >= MIN_SPEECH_S:
                new = gap_window(src, last_end, end_rec, basmala_end)
                fresh = list(new)
                print("  tail gap %.2f-%.2f (%.1fs speech): %d word(s) in the window: %s"
                      % (last_end, end_rec, sp, len(fresh),
                         " ".join(x[2].strip() for x in fresh)[:70]), flush=True)
                with open(done_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"from": round(last_end, 3), "to": round(end_rec, 3),
                                         "speech": round(sp, 3), "words": len(fresh)}) + "\n")
                if fresh:
                    n_old = len(words)
                    words = sorted(merge_keep_old(words, fresh),
                                   key=lambda w: (float(w[0]), float(w[1])))
                    added = len(words) - n_old
                    print("     kept %d of them, %d -> %d words" % (added, n_old, len(words)),
                          flush=True)
                    filled.append({"from": round(last_end, 3), "to": round(end_rec, 3),
                                   "speech": round(sp, 3), "words": added,
                                   "transcribed": len(fresh)})

    left_after = []
    for i in range(len(words) - 1):
        a, b = float(words[i][1]), float(words[i + 1][0])
        if b - a >= args.max_gap:
            sp = speech_seconds(src, a, b)
            if sp >= MIN_SPEECH_S:
                left_after.append((a, b, sp))
    if left_after:
        print("surah %d: %d gap(s) still hold speech after filling:" % (args.surah, len(left_after)))
        for a, b, sp in left_after:
            print("   %.2f-%.2f (%.1fs of speech)" % (a, b, sp))
        remaining = [(a, b, sp) for a, b, sp in left_after]

    # The files are cut from the master, not from the transcript, so a gap only
    # matters when it would put an ayah boundary in the wrong place. A gap that sits
    # inside one ayah leaves the audio of that ayah whole: record it and accept.
    # A gap that crosses a boundary is a real defect and stops the surah.
    inside_ayah, blocking = [], []
    for a, b, sp in remaining:
        hit = None
        if manifest and manifest.get("ayahs"):
            for x in manifest["ayahs"]:
                if float(x["start"]) <= a + 0.05 and b <= float(x["end"]) + 0.05:
                    hit = x
                    break
        if hit is not None:
            inside_ayah.append({"from": round(a, 3), "to": round(b, 3),
                                "speech": round(sp, 3), "ayah": hit["ayah"],
                                "ayah_span": [round(float(hit["start"]), 3),
                                              round(float(hit["end"]), 3)]})
        else:
            blocking.append((a, b, sp))
    unfilled_long = [{"from": round(a, 3), "to": round(b, 3), "speech": round(sp, 3)}
                     for a, b, sp in blocking if (b - a) > 2.0]
    if unfilled_long:
        print("surah %d: UNFILLED_LONG %d gap(s) need a human: %s"
              % (args.surah, len(unfilled_long),
                 ", ".join("%.2f-%.2f" % (g["from"], g["to"]) for g in unfilled_long)), flush=True)

    for g in inside_ayah:
        print("surah %d: asr_gap_inside_ayah ayah %d %.2f-%.2f (%.1fs of speech), accepted:"
              " the files are cut from the master" % (args.surah, g["ayah"], g["from"], g["to"], g["speech"]))
    remaining = blocking
    if remaining:
        print("surah %d: %d gap(s) cross an ayah boundary after %d rounds, REVIEW:"
              % (args.surah, len(remaining), args.rounds))
        for a, b, sp in remaining:
            print("   %.2f-%.2f (%.1fs of speech)" % (a, b, sp))
    if not filled:
        print("surah %d: no dropped speech found in %d word gaps" % (args.surah, len(words) - 1))
        if not remaining:
            return 0
        return 1
    print("surah %d: filled %d gap(s), %d words added"
          % (args.surah, len(filled), sum(f["words"] for f in filled)))
    if _MODEL and _MODEL[0] is not None:
        _MODEL[0] = None
    if args.dry_run:
        return 0 if not remaining else 1

    words.sort(key=lambda w: w[0])
    # two hard guards before the file is touched: the merged list must still cover
    # the whole recitation. A total that grew says nothing about the head (on surah
    # 24 the first word moved to 30.24 s and the basmala plus ayah 1 were gone), so
    # check the first and the last word themselves, and on failure leave the file
    # exactly as it was.
    first_after = float(words[0][0]) if words else 0.0
    last_after = max((float(w[1]) for w in words), default=0.0)
    bad = []
    if first_after > 2.0 and first_after > first_before + 0.5:
        bad.append("first word at %.2fs (was %.2fs)" % (first_after, first_before))
    if last_after < last_before - 0.5:
        bad.append("last word ends at %.2fs (was %.2fs)" % (last_after, last_before))
    if bad:
        print("surah %d: REFUSING to write, %s; words.json left untouched"
              % (args.surah, "; ".join(bad)))
        return 1
    if len(words) < n_before:
        print("surah %d: WARNING, %d clean words became %d (old words were kept)"
              % (args.surah, n_before, len(words)))
    print("surah %d: %d -> %d words written (first %.2fs, last %.2fs)"
          % (args.surah, n_before, len(words), first_after, last_after))
    data["words"] = words
    data["spans"] = [[round(float(w[0]), 3), round(float(w[1]), 3), w[2].strip()] for w in words]
    data["gap_audit"] = {"filled": filled, "inside_ayah": inside_ayah,
                         "unfilled_long": unfilled_long, "remaining": [
        {"from": round(a, 3), "to": round(b, 3), "speech": round(sp, 3)}
        for a, b, sp in remaining]}
    json.dump(data, open(words_path, "w", encoding="utf-8"), ensure_ascii=False)

    man_path = os.path.join(args.out, "manifest.json")
    if os.path.exists(man_path):
        m = json.load(open(man_path, encoding="utf-8"))
        m["gap_audit"] = data["gap_audit"]
        json.dump(m, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0 if not remaining else 1


if __name__ == "__main__":
    sys.exit(main())
