#!/usr/bin/env python3
"""128k version: stream copy the same boundaries from the stereo master."""
import json, os, subprocess, sys
build, out = sys.argv[1], sys.argv[2]
man = json.load(open(os.path.join(build, "manifest.json")))
os.makedirs(out, exist_ok=True)
for ay in man["ayahs"]:
    dst = os.path.join(out, ay["file"])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % ay["start"],
                    "-to", "%.3f" % ay["end"], "-i", man["source"], "-map", "0:a",
                    "-c", "copy", dst], check=True)
man2 = dict(man); man2["bitrate"] = "128k"; man2["channels"] = 2
man2["note"] = "stream copy from the stereo master on the same boundaries"
json.dump(man2, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
for fn in ("report.csv",):
    open(os.path.join(out, fn), "w").write(open(os.path.join(build, fn)).read())
print("wrote", len(man["ayahs"]), "files")
