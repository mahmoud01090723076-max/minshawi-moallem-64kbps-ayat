"""Precompute the master's frame energy next to a build, once.

round_trip_check decodes the whole master to get the frame dB it needs for the
PASS_ACOUSTIC fallback. For a long surah that decode is most of a short run window,
and because it happens after the structural alignment the run never reached its first
boundary. This writes <out>/db.npy + <out>/db.stamp so every later run starts at the
first unchecked boundary.

usage: prep_db.py --surah 2 --audio src --out build/002
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    master = os.path.join(args.audio, "%03d.mp3" % args.surah)
    stamp = "%d:%d" % (os.path.getsize(master), int(os.path.getmtime(master)))
    cache = os.path.join(args.out, "db.npy")
    stamp_path = os.path.join(args.out, "db.stamp")
    if os.path.exists(cache) and os.path.exists(stamp_path):
        if open(stamp_path, encoding="utf-8").read().strip() == stamp:
            print("db already cached")
            return 0
    db = checks.frame_db(checks.decode_pcm(master))
    import numpy as np
    np.save(cache, db)
    open(stamp_path, "w", encoding="utf-8").write(stamp)
    print("frames: %d  threshold: %.1f dB" % (len(db), checks.silence_threshold(db)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
