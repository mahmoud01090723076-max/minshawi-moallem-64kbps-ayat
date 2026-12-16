#!/usr/bin/env python3
"""
Chunked transcription driver for align_surah.py, for long surahs on machines that
kill a command after a short wall-clock window (120 s in some sandboxes).

align_surah.py transcribes the whole surah in a single call. This driver does not
change the pipeline: it imports align_surah, checks and watermark unchanged, and
replaces only align_surah.transcribe with a version that transcribes the same
recitation in pieces, caches every piece's word timings on disk, and hands
align_surah.main() the merged word list. main() then runs untouched: same
alignment, same four boundary checks, same cutting, same manifest.json and
report.csv. Every piece goes through align_surah.transcribe itself, so the
whisper settings are the packaged ones.

Pieces are cut in silence, not at a fixed clock time: each cut point is snapped
to the quietest frame within +/- --search seconds of the target, using the same
frame energy and silence threshold checks.py uses for the ayah boundaries. A cut
in silence never splits a word, so the merged word list stays the one a whole
file transcription produces.

Run it again and again until it exits 0:

    python3 scripts/transcribe_long.py --surah 2 --audio A --text uthmani.json --out out/002

    exit 75  transcription cache still filling, run again
    exit 0   align_surah.main() ran to completion

Options
  --chunk-step  seconds between cut points (default 240, multiple of 30 so the
                piece grid matches whisper's internal 30 s window grid)
  --search      how far a cut point may move to find silence (default 4.0 s)
  --overlap     seconds of audio repeated either side of a cut (default 0.4)
  --cache       cache directory (default <out>/_asr_cache)
  --budget      seconds of transcription to attempt in this call (default 95)
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

# the pack (align_surah.py, checks.py, watermark.py) is the directory holding scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks
import mufassal
import watermark

CACHE_VERSION = 2


def clean_words(words, tol=0.03):
    """Drop the duplicate tokens the piece merge leaves at its boundaries.

    Two pieces overlap, so the words around a cut are transcribed twice and the
    merge keeps both copies; the second copy can come out with zero length (surah
    10 held four copies of [1460.23, 1460.23]). A token with no time breaks every
    count and every boundary check downstream, so a word is dropped when it is
    0.01 s or shorter, or when another word's span already contains it.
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
        print("  clean_words: dropped %d duplicate/zero-length token(s), %d -> %d words"
              % (dropped, len(words), len(kept)), flush=True)
    return kept


def recitation_wav(src, surah, end_of_recitation):
    """The same extraction align_surah.main() does, so piece cuts are sample accurate.

    Kept between calls: decoding the whole surah again on every call would eat the
    budget that belongs to transcription.
    """
    wav = "/tmp/_surah_%03d.wav" % surah
    ok = False
    if os.path.exists(wav):
        try:
            d = float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries",
                                      "format=duration", "-of", "csv=p=0", wav],
                                     capture_output=True, text=True).stdout.strip() or 0)
            ok = abs(d - end_of_recitation) < 0.05
        except Exception:
            ok = False
    if not ok:
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-t", f"{end_of_recitation:.3f}",
                        "-i", src, "-ac", "1", "-ar", "16000", wav], check=True)
    return wav


def find_silence_cut(wav, target, search=4.0):
    """Nearest quietest frame to `target` within +/- search seconds, in silence."""
    lo = max(0.0, target - search)
    dur = 2 * search
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{lo:.3f}", "-t", f"{dur:.3f}",
                          "-i", wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, dtype="<f4")
    if len(x) < 1600:
        return target
    db = checks.frame_db(x)
    thr = checks.silence_threshold(db)
    quiet = np.where(db < thr)[0]
    if len(quiet) == 0:
        return target
    times = lo + quiet * checks.FRAME_MS / 1000.0
    return round(float(times[np.argmin(np.abs(times - target))]), 3)


MIN_PIECE_S = 30.0   # a piece shorter than this transcribes badly, so it is merged back


def cut_points(wav, total, step, search):
    cuts, prev = [0.0], 0.0
    while prev + step < total - MIN_PIECE_S:
        c = find_silence_cut(wav, prev + step, search)
        if c <= prev + MIN_PIECE_S:
            c = prev + step
        cuts.append(c)
        prev = c
    cuts.append(round(total, 3))
    return cuts


def pieces(cuts, overlap):
    out = []
    last = len(cuts) - 2
    for i in range(len(cuts) - 1):
        start = max(0.0, cuts[i] - (overlap if i > 0 else 0.0))
        end = min(cuts[-1], cuts[i + 1] + (overlap if i < last else 0.0))
        out.append((round(start, 3), round(end, 3), cuts[i + 1]))
    return out


def cache_path(cache_dir, start):
    return os.path.join(cache_dir, "piece_%09.3f.json" % start)


def load_cache(cache_dir, start, end, meta):
    p = cache_path(cache_dir, start)
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        return None
    if d.get("meta") != meta or abs(d.get("end", -1) - end) > 1e-3:
        return None
    return d["words"]


def merge(words_by_piece, pcs):
    merged = []
    last = len(pcs) - 1
    for i, (start, end, cut) in enumerate(pcs):
        for w in words_by_piece[i]:
            if i < last and (w[0] + w[1]) / 2.0 > cut:
                continue
            merged.append([float(w[0]), float(w[1]), w[2]])
    merged.sort(key=lambda w: (w[0], w[1]))
    return merged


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
    ap.add_argument("--chunk-step", type=float, default=240.0)
    ap.add_argument("--search", type=float, default=4.0)
    ap.add_argument("--overlap", type=float, default=0.4)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--budget", type=float, default=95.0)
    ap.add_argument("--no-watermark", action="store_true",
                    help="source carries no spoken watermark: skip the template search "
                         "(default keeps the template behaviour)")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    if not os.path.exists(src):
        sys.exit("missing audio: %s" % src)

    if args.no_watermark:
        template = None
    else:
        template = watermark.build_template(os.path.join(args.audio, "078.mp3"))

    cache_dir = args.cache or os.path.join(args.out, "_asr_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # the recitation end and the piece grid are fixed per surah; work them out once
    plan_path = os.path.join(cache_dir, "plan.json")
    plan = None
    if os.path.exists(plan_path):
        try:
            plan = json.load(open(plan_path, encoding="utf-8"))
        except Exception:
            plan = None
    if plan and plan.get("step") == args.chunk_step and plan.get("search") == args.search \
            and plan.get("audio_size") == os.path.getsize(src):
        end_of_recitation = plan["end_of_recitation"]
        wm_found, wm_score, cuts = plan["watermark_found"], plan["watermark_score"], plan["cuts"]
    else:
        end_of_recitation, wm_found, wm_score = A.recitation_end(src, template)
        wav = recitation_wav(src, args.surah, end_of_recitation)
        cuts = cut_points(wav, end_of_recitation, args.chunk_step, args.search)
        json.dump({"end_of_recitation": end_of_recitation, "watermark_found": wm_found,
                   "watermark_score": wm_score, "cuts": cuts, "step": args.chunk_step,
                   "search": args.search, "audio_size": os.path.getsize(src)},
                  open(plan_path, "w"), ensure_ascii=False)

    pcs = pieces(cuts, args.overlap)

    meta = {"v": CACHE_VERSION, "cuts": cuts, "overlap": args.overlap,
            "model": args.model, "compute": args.compute, "device": args.device}

    missing = [i for i, (s, e, c) in enumerate(pcs) if load_cache(cache_dir, s, e, meta) is None]
    print("surah %d: end_of_recitation=%.2fs watermark=%s(%.3f) pieces=%d cached=%d missing=%d"
          % (args.surah, end_of_recitation, wm_found, wm_score,
             len(pcs), len(pcs) - len(missing), len(missing)), flush=True)

    if missing:
        wav = recitation_wav(src, args.surah, end_of_recitation)
        t0 = time.time()
        done = 0
        for i in missing:
            if done and time.time() - t0 > args.budget:
                break
            s, e, c = pcs[i]
            piece = "/tmp/_piece_%03d_%09.3f.wav" % (args.surah, s)
            subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{s:.3f}",
                            "-t", f"{e - s:.3f}", "-i", wav,
                            "-ac", "1", "-ar", "16000", piece], check=True)
            words, _ = A.transcribe(piece, args.model, args.compute, args.device)
            words = [[float(w[0]) + s, float(w[1]) + s, w[2]] for w in words]
            json.dump({"meta": meta, "start": s, "end": e, "words": words},
                      open(cache_path(cache_dir, s), "w"), ensure_ascii=False)
            os.remove(piece)
            done += 1
            print("  piece %d/%d [%.1f-%.1f] %d words (%.0fs elapsed)"
                  % (i + 1, len(pcs), s, e, len(words), time.time() - t0), flush=True)
        left = [i for i, (s, e, c) in enumerate(pcs) if load_cache(cache_dir, s, e, meta) is None]
        print("cache: %d/%d pieces done, %d left"
              % (len(pcs) - len(left), len(pcs), len(left)), flush=True)
        if left:
            sys.exit(75)

    words_by_piece = [load_cache(cache_dir, s, e, meta) for s, e, c in pcs]
    merged = clean_words(mufassal.map_words(merge(words_by_piece, pcs)))

    def chunked_transcribe(path, model_name, compute_type, device):
        return merged, None

    A.transcribe = chunked_transcribe
    sys.argv = ["align_surah.py", "--surah", str(args.surah), "--audio", args.audio,
                "--text", args.text, "--out", args.out, "--model", args.model,
                "--compute", args.compute, "--device", args.device,
                "--bitrate", args.bitrate]
    if args.no_watermark:
        # align_surah would otherwise search for the spoken watermark template and fail
        # on a source that carries none (this mushaf's master is clean)
        sys.argv.append("--no-watermark")
    A.main()


if __name__ == "__main__":
    main()
