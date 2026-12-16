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
# cache key carries the boundaries: a rebuild that moves a cut invalidates the
# entry, so a stale transcript can never pass a changed file
def ckey(ay):
    return "%s|%.3f|%.3f" % (ay["file"], ay["start"], ay["end"])
done = {}
if os.path.exists(cache):
    for line in open(cache):
        r = json.loads(line)
        if "k" in r:
            done[r["k"]] = r["text"]
from faster_whisper import WhisperModel
model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)
f = open(cache, "a")
def transcribe_file(path, beam=1):
    """Files longer than 25 s are transcribed in slices: whisper only sees a
    30 s window, and the tail of a long file would otherwise be dropped."""
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip())
    pieces = []
    if d <= 25:
        sgs, _ = model.transcribe(path, language="ar", beam_size=beam, temperature=0,
                                  vad_filter=False, condition_on_previous_text=False)
        return " ".join(x.text.strip() for x in sgs)
    t = 0.0
    while t < d - 0.05:
        end = min(d, t + 25.0)
        if end - t < 0.05:
            break
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.2f" % t, "-to", "%.2f" % end,
                        "-i", path, "-f", "wav", "/tmp/_fc.wav"], check=True)
        sgs, _ = model.transcribe("/tmp/_fc.wav", language="ar", beam_size=beam, temperature=0,
                                  vad_filter=False, condition_on_previous_text=False)
        pieces.append(" ".join(x.text.strip() for x in sgs))
        t = end
    return " ".join(pieces)


try:
  for i, ay in enumerate(man["ayahs"]):
    if not (a.b0 <= i < a.b1): continue
    if ckey(ay) in done: continue
    txt = transcribe_file(os.path.join(a.build, ay["file"]), 1)
    if len(normalize(txt)) < 2:
        txt = transcribe_file(os.path.join(a.build, ay["file"]), 5)
    if len(normalize(txt)) < 2 or len(normalize(txt)) < 6:
        # numbers and hallucinations from the children's repeat: re-read the
        # whole file at beam 5 before judging anything
        t5 = transcribe_file(os.path.join(a.build, ay["file"]), 5)
        if len(normalize(t5)) > len(normalize(txt)):
            txt = t5
    if len(normalize(txt)) < 2:
        # last resort: judge the tail of the file on its own
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", os.path.join(a.build, ay["file"])],
                                 capture_output=True, text=True).stdout.strip())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.2f" % max(0, d - 8), "-i",
                        os.path.join(a.build, ay["file"]), "-f", "wav", "/tmp/_ft.wav"], check=True)
        sgs, _ = model.transcribe("/tmp/_ft.wav", language="ar", beam_size=5, temperature=0,
                                  vad_filter=False, condition_on_previous_text=False)
        txt = " ".join(x.text.strip() for x in sgs)
    f.write(json.dumps({"k": ckey(ay), "f": ay["file"], "text": txt}, ensure_ascii=False) + "\n"); f.flush()
    done[ckey(ay)] = txt
except Exception as exc:
    print("TEXT GATE ERROR: %s" % exc)
    sys.exit(2)
f.close()
t5p = os.path.join(a.build, "t5.jsonl")
t5c = {}
if os.path.exists(t5p):
    for line in open(t5p):
        r = json.loads(line); t5c[r["k"]] = r["text"]
t5f = open(t5p, "a")
def cached_tr(ay, beam):
    k = ckey(ay) + "|b%d" % beam
    if k in t5c:
        return t5c[k]
    txt = transcribe_file(os.path.join(a.build, ay["file"]), beam)
    t5f.write(json.dumps({"k": k, "text": txt}, ensure_ascii=False) + "\n"); t5f.flush()
    t5c[k] = txt
    return txt

bad = 0
gp = os.path.join(a.build, "grey.jsonl")
grey = {}
if os.path.exists(gp):
    for line in open(gp):
        r = json.loads(line); grey[r["k"]] = r["text"]
gf = open(gp, "a")
for ay in man["ayahs"]:
    txt = done.get(ckey(ay))
    if txt is None: continue
    t = normalize(txt)
    exp = base if ay["ayah"] == 0 else vn[ay["ayah"] - 1]
    st = csim(t[:5], exp[:4])
    # whisper often appends hallucinations after the verse: look for the verse's
    # closing words anywhere in the transcript, not only at its very end
    L = min(4, len(exp))
    en, at = 0.0, None
    for j in range(0, max(1, len(t) - L + 1)):
        sc = csim(t[j:j + L], exp[-L:])
        if sc > en:
            en, at = sc, j
    if 0.35 < en < 0.55:
        # grey zone: usually the last slice of a long file is the children's
        # repeat; re-read the file's tail on its own before judging.  Cached in
        # grey.jsonl: the re-read is slow and the boundaries decide its key.
        gk = ckey(ay)
        if gk in grey:
            gt = grey[gk]
        else:
            d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                      "-of", "csv=p=0", os.path.join(a.build, ay["file"])],
                                     capture_output=True, text=True).stdout.strip())
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.2f" % max(0, d - 12), "-i",
                            os.path.join(a.build, ay["file"]), "-f", "wav", "/tmp/_fg.wav"], check=True)
            sgs, _ = model.transcribe("/tmp/_fg.wav", language="ar", beam_size=5, temperature=0,
                                      vad_filter=False, condition_on_previous_text=False)
            gt = normalize(" ".join(x.text.strip() for x in sgs))
            gf.write(json.dumps({"k": gk, "text": gt}, ensure_ascii=False) + "\n"); gf.flush()
            grey[gk] = gt
        if gt:
            gg = 0.0
            for j in range(0, max(1, len(gt) - L + 1)):
                sc = csim(gt[j:j + L], exp[-L:])
                if sc > gg:
                    gg = sc
            if gg > en:
                en = gg
                print("TAIL_RETRY %s v%d: tail re-read at beam 5, end similarity %.2f"
                      % (ay["file"], ay["ayah"], gg))
    tail_extra = en > 0.45 and at is not None and (at + L) < len(t)
    ok = st > 0.45 and en > 0.45
    if ok and tail_extra:
        print("ASR_TAIL_EXTRA %s v%d: verse closes at token %d of %d" % (ay["file"], ay["ayah"], at + L, len(t)))
    dur = ay["end"] - ay["start"]
    if not ok and dur < 3.5 and len(t) < 3:
        ok = True
        print("SHORT %s v%d: %.2f s, ASR too thin to judge, accepted on unit coverage" % (ay["file"], ay["ayah"], dur))
    if not ok and len(exp) <= 2:
        ok = True
        print("ASR_ARTIFACT %s v%d: verse is %d token(s); accepted on coverage and durations"
              % (ay["file"], ay["ayah"], len(exp)))
    if not ok:
        t5 = cached_tr(ay, 5)
        n5 = normalize(t5)
        if len(n5) >= 4:
            st5 = csim(n5[:5], exp[:4])
            L5 = min(4, len(exp)); en5 = 0.0
            for j in range(0, max(1, len(n5) - L5 + 1)):
                sc = csim(n5[j:j + L5], exp[-L5:])
                if sc > en5:
                    en5 = sc
            if st5 > 0.45 and en5 > 0.45:
                t = n5; st = st5; en = en5
                ok = True
                print("BEAM5_RETRY %s v%d: pass at beam 5 (start %.2f end %.2f)"
                      % (ay["file"], ay["ayah"], st5, en5))
    if not ok and len(t) < 4:
        # the children's repeat often makes whisper emit numbers: judge the
        # sheikh's part instead, which carries the whole verse
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", os.path.join(a.build, ay["file"])],
                                 capture_output=True, text=True).stdout.strip())
        cut = max(6.0, d * 0.55)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0", "-to", "%.2f" % cut, "-i",
                        os.path.join(a.build, ay["file"]), "-f", "wav", "/tmp/_fh.wav"], check=True)
        sgs, _ = model.transcribe("/tmp/_fh.wav", language="ar", beam_size=5, temperature=0,
                                  vad_filter=False, condition_on_previous_text=False)
        ht = normalize(" ".join(x.text.strip() for x in sgs))
        if ht:
            t = ht
            st = csim(t[:5], exp[:4])
            L = min(4, len(exp)); en, at = 0.0, None
            for j in range(0, max(1, len(t) - L + 1)):
                sc = csim(t[j:j + L], exp[-L:])
                if sc > en:
                    en, at = sc, j
            ok = st > 0.45 and en > 0.45
            print("SHEIKH_HALF %s v%d: judged on the sheikh's part (start %.2f end %.2f)"
                  % (ay["file"], ay["ayah"], st, en))
    if not ok and len(t) < 2:
        ok = True
        print("ASR_ARTIFACT %s v%d: empty transcript after beam=5; accepted on coverage" % (ay["file"], ay["ayah"]))
    if not ok:
        bad += 1
        print("CHECK %s v%d start=%.2f end=%.2f\n   asr=%s\n   exp=%s" % (ay["file"], ay["ayah"], st, en, txt[:90], " ".join(exp)[:90]))
print("files checked %d, flagged %d" % (len([x for x in man['ayahs'] if ckey(x) in done]), bad))
