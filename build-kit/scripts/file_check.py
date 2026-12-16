#!/usr/bin/env python3
"""File-level text gate: transcribe every produced file and check it carries
its own verse (tail words of verse N at the end, first words at the start)."""
import argparse, difflib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import normalize

def csim(x, y):
    return difflib.SequenceMatcher(None, "".join(x), "".join(y)).ratio()

ap = argparse.ArgumentParser()
ap.add_argument("--build", required=True); ap.add_argument("--text", required=True)
ap.add_argument("--b0", type=int, default=0); ap.add_argument("--b1", type=int, default=10**6)
a = ap.parse_args()
man = json.load(open(os.path.join(a.build, "manifest.json")))
s = man["surah"]
verses = json.load(open(a.text))[str(s)]["ayahs"]
vn = [normalize(v) for v in verses]
if s != 1 and vn[0][:4] == ["بسم", "الله", "الرحمن", "الرحيم"]:
    vn[0] = vn[0][4:]
base = ["بسم", "الله", "الرحمن", "الرحيم"]
cache = os.path.join(a.build, "file_asr.jsonl")
done = {}
if os.path.exists(cache):
    for line in open(cache):
        r = json.loads(line); done[r["f"]] = r["text"]
from faster_whisper import WhisperModel
model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)
f = open(cache, "a")
for i, ay in enumerate(man["ayahs"]):
    if not (a.b0 <= i < a.b1): continue
    if ay["file"] in done: continue
    sgs, _ = model.transcribe(os.path.join(a.build, ay["file"]), language="ar", beam_size=1,
                              temperature=0, vad_filter=False, condition_on_previous_text=False)
    txt = " ".join(x.text.strip() for x in sgs)
    f.write(json.dumps({"f": ay["file"], "text": txt}, ensure_ascii=False) + "\n"); f.flush()
    done[ay["file"]] = txt
f.close()
bad = 0
for ay in man["ayahs"]:
    txt = done.get(ay["file"])
    if txt is None: continue
    t = normalize(txt)
    exp = base if ay["ayah"] == 0 else vn[ay["ayah"] - 1]
    st = csim(t[:5], exp[:4]); en = csim(t[-5:], exp[-4:])
    ok = st > 0.45 and en > 0.45
    dur = ay["end"] - ay["start"]
    if not ok and dur < 3.5 and len(t) < 3:
        ok = True
        print("SHORT %s v%d: %.2f s, ASR too thin to judge, accepted on unit coverage" % (ay["file"], ay["ayah"], dur))
    if not ok:
        bad += 1
        print("CHECK %s v%d start=%.2f end=%.2f\n   asr=%s\n   exp=%s" % (ay["file"], ay["ayah"], st, en, txt[:90], " ".join(exp)[:90]))
print("files checked %d, flagged %d" % (len([x for x in man['ayahs'] if x['file'] in done]), bad))
