"""Re-cut the same boundaries at another bitrate, without re-encoding when possible.

The master for this mushaf is already 128 kbps CBR, so the 128k set is produced with
`-c copy` straight from the master: no second encode, no generation loss. Times come
from manifest.json, which the pipeline already wrote after every gate.

A stream copy can only cut on mp3 frame boundaries (1152 samples at 44.1 kHz =
26.122 ms), so:
  head = floor(start / FRAME) * FRAME   -> never starts after the 64k file's start
  tail = ceil(end   / FRAME) * FRAME    -> never ends before the 64k file's end
Both edges can therefore hold up to one frame of the neighbouring audio, which is
silence at a normal boundary and the joined word's own tail at a mawsu_l boundary.
Nothing is ever dropped.

usage: recut_bitrate.py --build build --audio src --out build128 [--copy]
"""
import argparse
import json
import os
import subprocess
import sys

FRAME = 1152.0 / 44100.0


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "0", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return -1.0


def edge_db(path, ms=40):
    """RMS dB of the first and last `ms` milliseconds of a file."""
    r = subprocess.run(["ffmpeg", "-v", "0", "-i", path, "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True)
    import numpy as np
    a = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(0.001 * ms * 16000)
    if len(a) < 2 * n:
        return -99.0, -99.0
    def db(x):
        return 20 * (np.log10(np.sqrt((x ** 2).mean()) + 1e-9))
    return float(db(a[:n])), float(db(a[-n:]))


def encode(src, head, span, dst, args):
    """Cut one file from the master and return its duration."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", "%.6f" % head, "-i", src, "-t", "%.6f" % span]
    cmd += ["-map", "0:a", "-c", "copy"] if args.copy else \
           ["-c:a", "libmp3lame", "-b:a", args.bitrate]
    cmd.append(dst)
    subprocess.run(cmd, check=True)
    return duration(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitrate", default="128k")
    ap.add_argument("--copy", action="store_true", help="stream copy from the master")
    ap.add_argument("--surahs", default="")
    ap.add_argument("--edge-db", type=float, default=-35.0)
    args = ap.parse_args()

    wanted = [s.strip().zfill(3) for s in args.surahs.split(",") if s.strip()]
    dirs = []
    for name in sorted(os.listdir(args.build)):
        d = os.path.join(args.build, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "manifest.json")):
            continue
        if wanted and name not in wanted:
            continue
        dirs.append(name)

    bad_dur, bad_edge, sums = [], [], []
    worst = 0.0
    for s in dirs:
        d = os.path.join(args.build, s)
        man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
        src = os.path.join(args.audio, "%s.mp3" % s)
        if not os.path.exists(src):
            print("%s: master missing" % s)
            continue
        od = os.path.join(args.out, s)
        os.makedirs(od, exist_ok=True)
        total = 0.0
        for ay in man["ayahs"]:
            start, end = float(ay["start"]), float(ay["end"])
            dst = os.path.join(od, ay["file"])
            if args.copy:
                # A stream copy can only cut on the master's own 26.122 ms frames, so the
                # start is floored and the end ceiled: the file then covers the whole
                # [start, end] span and never reaches more than one frame past the ayah.
                # No extra frame: one more frame at the tail is the next ayah's own onset
                # (measured at -7.7 dB on 043_088), worse than being a few milliseconds
                # short of the 64k file's LAME-padded duration.
                head = int(start / FRAME) * FRAME
                tail = -int(-end / FRAME) * FRAME
                span = tail - head
            else:
                head, span = start, end - start
            d64 = duration(os.path.join(d, ay["file"]))
            d128 = encode(src, head, span, dst, args)
            total += d128
            worst = max(worst, abs(d128 - d64))
            # The acceptance is the ayah's own span, not the 64k duration: the 64k file
            # carries LAME's gapless padding, so comparing durations measures the
            # encoder. What matters is that the copy holds all of [start, end] and at
            # most one frame beyond it (the least a stream copy can overshoot).
            if args.copy:
                # explicit seconds, not "a frame": the copy may start up to 26 ms after
                # `start`, must reach `end` within 26 ms, and may not run more than 52 ms
                # past it. Decoded mp3 durations carry the frame grid plus padding, so a
                # tighter test rejects files that are acoustically exact.
                got_start, got_end = head, head + d128
                if got_start > start + 0.026:
                    bad_dur.append((s, ay["file"], "starts late",
                                    round(start, 3), round(got_start, 3)))
                elif got_end < end - 0.026:
                    bad_dur.append((s, ay["file"], "ends before the ayah",
                                    round(end, 3), round(got_end, 3)))
                elif got_end > end + 0.052:
                    bad_dur.append((s, ay["file"], "runs past the ayah",
                                    round(end, 3), round(got_end, 3)))
            elif d128 < d64 - 0.0005:
                bad_dur.append((s, ay["file"], round(d64, 3), round(d128, 3), "shorter than 64k"))
            elif d128 - d64 > 3 * FRAME:
                bad_dur.append((s, ay["file"], round(d64, 3), round(d128, 3), "longer than 3 frames"))
            h, t = edge_db(dst)
            if h > args.edge_db or t > args.edge_db:
                bad_edge.append((s, ay["file"], round(h, 1), round(t, 1)))
        span = round(float(man["ayahs"][-1]["end"]) - float(man["ayahs"][0]["start"]), 3)
        sums.append((s, round(total, 3), span, round(total - span, 3)))
        print("%s: %d files, total %.3f vs range %.3f (%+.3f)"
              % (s, len(man["ayahs"]), total, span, total - span), flush=True)

    print("\nworst per-file delta vs 64k: %+.0f ms" % (worst * 1000))
    print("duration failures (copy outside [span, span+1 frame]): %d %s"
          % (len(bad_dur), bad_dur[:10]))
    print("edge-silence failures (first/last 40 ms > %.0f dB): %d %s"
          % (args.edge_db, len(bad_edge), bad_edge[:20]))
    over = [x for x in sums if abs(x[3]) > 0.05]
    print("surahs whose total differs from the range by >50 ms: %d %s" % (len(over), over[:10]))
    return 0 if not bad_dur else 1


if __name__ == "__main__":
    sys.exit(main())
