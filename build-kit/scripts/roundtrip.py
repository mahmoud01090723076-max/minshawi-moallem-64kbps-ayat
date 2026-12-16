#!/usr/bin/env python3
"""Round-trip gate for the teacher mushaf: one 12 s window centred on each cut,
transcribed from the MASTER with word timestamps, split at the cut, then the
tail must end with the verse's last words and the head must start with the next
verse's first words (and must not still be on the previous verse)."""
import argparse, csv, difflib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import normalize

def csim(x, y):
    return difflib.SequenceMatcher(None, "".join(x), "".join(y)).ratio()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True); ap.add_argument("--text", required=True)
    ap.add_argument("--b0", type=int, default=0); ap.add_argument("--b1", type=int, default=10**6)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.build, "manifest.json")))
    s = man["surah"]
    verses = json.load(open(a.text))[str(s)]["ayahs"]
    vn = [normalize(v) for v in verses]
    if s != 1 and vn[0][:4] == ["بسم", "الله", "الرحمن", "الرحيم"]:
        vn[0] = vn[0][4:]
    base = ["بسم", "الله", "الرحمن", "الرحيم"]
    rows = list(csv.DictReader(open(os.path.join(a.build, "report.csv"))))
    cache = a.cache or os.path.join(a.build, "roundtrip.jsonl")
    done = {}
    if os.path.exists(cache):
        for line in open(cache):
            try:
                r = json.loads(line); done[r["b"]] = r
            except Exception:
                pass
    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)
    f = open(cache, "a")
    for r in rows:
        k = int(r["boundary"]); t = float(r["time"])
        if not (a.b0 <= k < a.b1) or k in done:
            continue
        ss = max(0.0, t - 6.0); to = t + 6.0
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(ss), "-to", str(to),
                        "-i", man["source"], "-ac", "1", "-ar", "16000", "-f", "wav", "/tmp/_rt.wav"], check=True)
        sgs, _ = model.transcribe("/tmp/_rt.wav", language="ar", beam_size=1, temperature=0,
                                  word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
        tail, head = [], []
        for sg in sgs:
            for w in sg.words:
                (tail if ss + w.start < t else head).append(w.word.strip())
        rec = dict(b=k, t=t, tail=" ".join(tail), head=" ".join(head))
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        done[k] = rec
    f.close()
    bad = 0; checked = 0
    for r in rows:
        k = int(r["boundary"])
        if k not in done:
            continue
        checked += 1
        rec = done[k]
        left = man["ayahs"][k - 1]
        exp = base if left["ayah"] == 0 else vn[left["ayah"] - 1]
        tail = normalize(rec["tail"])
        ok = csim(tail[-4:], exp[-3:]) > 0.45 or tail[-2:] == exp[-2:]
        note = "tail %.2f" % csim(tail[-4:], exp[-3:])
        if k < len(man["ayahs"]):
            nv = man["ayahs"][k]["ayah"]
            exp2 = base if nv == 0 else vn[nv - 1]
            head = normalize(rec["head"])
            ok = ok and csim(head[:4], exp2[:3]) > 0.45
            ok = ok and csim(head[:3], exp2[:3]) >= csim(head[:3], exp[-3:])
            note += " head %.2f" % csim(head[:4], exp2[:3])
        if not ok:
            bad += 1
            print("FAIL b%-3d t=%.2f  %s\n   tail=%s\n   head=%s" % (k, rec["t"], note, rec["tail"][-60:], rec["head"][:60]))
    print("checked %d  fail %d" % (checked, bad))

if __name__ == "__main__":
    main()
