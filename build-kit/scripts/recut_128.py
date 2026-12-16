#!/usr/bin/env python3
"""128k version: stream copy from the stereo master, tiled without drift.

An mp3 stream copy can only start on a frame boundary, so a cut at t lands
within one frame of t.  Cutting every file independently from the nominal
boundary lets that error add up (078: +0.93 s over 41 files).  Instead each
file is cut from the *measured* end of the previous file, so the durations tile
the timeline exactly and no offset can accumulate.  Content still starts within
one mp3 frame (26 ms) of its boundary.
"""
import json, os, subprocess, sys

def probe(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", p], capture_output=True, text=True).stdout.strip())

build, out = sys.argv[1], sys.argv[2]
man = json.load(open(os.path.join(build, "manifest.json")))
os.makedirs(out, exist_ok=True)
cut = 0.0
total = 0.0
last = man["ayahs"][-1]
for ay in man["ayahs"]:
    dst = os.path.join(out, ay["file"])
    # the final file must reach the master's last frame: a stream copy stops at
    # the last complete frame, so give it a little slack at the end
    span = ay["end"] - cut + (0.2 if ay is last else 0.0)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % cut, "-t", "%.3f" % span,
                    "-i", man["source"], "-map", "0:a", "-c", "copy", dst], check=True)
    d = probe(dst)
    total += d
    cut = round(cut + d, 3)
man2 = dict(man); man2["bitrate"] = "128k"; man2["channels"] = 2
man2["note"] = "stream copy from the stereo master, each file cut from the measured end of the previous one"
man2["total_duration"] = round(total, 3)
json.dump(man2, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
open(os.path.join(out, "report.csv"), "w").write(open(os.path.join(build, "report.csv")).read())
# the coverage gate judges the cut files against the unit timeline
src_units = os.path.join(build, "units.json")
if os.path.exists(src_units):
    open(os.path.join(out, "units.json"), "w").write(open(src_units).read())
span = man["range_end"] - man["range_start"]
print("files %d  sum %.3f  range %.3f  delta %.3f" % (len(man["ayahs"]), total, span, total - span))
