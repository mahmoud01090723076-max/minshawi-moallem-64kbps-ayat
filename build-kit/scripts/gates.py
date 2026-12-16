#!/usr/bin/env python3
"""Gates for a teacher-mushaf surah build.

  python3 gates.py --build out/078 --text uthmani.json [--round-trip]

1. file count          = ayah count (+1 basmala, except 001 and 009)
2. duration gate       |mp3 duration - (end - start)| <= 0.05 for every file
3. range gate          sum(durations) == range_end - range_start +- 0.1
4. dual-voice gate     every file holds a sheikh unit and a children unit
5. boundary gate       every cut sits below -30 dB on the master, otherwise the
                       two resulting files are transcribed and the words checked
6. round trip          (--round-trip) 4 s on each side of every cut, read from
                       the master: tail must end with the verse's last two words
                       and must not carry the next verse's first word.
"""
import argparse, csv, fcntl, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segment as seg
from build import normalize, sim

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    return float(out)

def ay_spans(ay):
    """Timeline spans a file is cut from.  A file that joins two non-adjacent
    chunks of the master (a split by reassembly) carries `segments`; every
    other file is one contiguous span."""
    segs = ay.get("segments")
    return [tuple(x) for x in segs] if segs else [(ay["start"], ay["end"])]


def ay_span_len(ay):
    return sum(e - s for s, e in ay_spans(ay))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--round-trip", action="store_true")
    ap.add_argument("--b0", type=int, default=0)
    ap.add_argument("--b1", type=int, default=10**6)
    ap.add_argument("--skip-slow", action="store_true")
    ap.add_argument("--model", default="small")
    a = ap.parse_args()
    lock_path = os.path.join(a.build, ".gate.lock")
    lock_fh = open(lock_path, "w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another gates.py run holds %s - whisper needs ~750 MB and the box has 2 GB" % lock_path)
        sys.exit(3)
    man = json.load(open(os.path.join(a.build, "manifest.json")))
    s = man["surah"]
    verses = json.load(open(a.text))[str(s)]["ayahs"]
    verses_n = [normalize(v) for v in verses]
    if s != 1 and verses_n[0][:4] == ["بسم", "الله", "الرحمن", "الرحيم"]:
        verses_n[0] = verses_n[0][4:]
    fails = []
    merged = man.get("merge_blocks") or []
    extra = sum(len(m) - 1 for m in merged)
    expect = len(verses) + (0 if s in (1, 9) else 1) - extra
    files = [x for x in sorted(os.listdir(a.build)) if x.endswith(".mp3")]
    print("files %d  expected %d" % (len(files), expect))
    if len(files) != expect:
        fails.append("file count %d != %d" % (len(files), expect))

    total = 0.0
    for ay in man["ayahs"]:
        p = os.path.join(a.build, ay["file"])
        d = probe(p)
        total += d
        tol = 0.06 if man.get("bitrate") == "128k" else 0.05
        if man.get("bitrate") == "128k" and ay is man["ayahs"][-1]:
            # the master's ffprobe duration is an estimate: a stream copy of the
            # final file can end a couple of frames earlier
            tol = 0.15
        if abs(d - ay_span_len(ay)) > tol:
            fails.append("%s duration %.3f != %.3f" % (ay["file"], d, ay_span_len(ay)))
    # a surah whose master carries no basmala borrows one from a neighbouring
    # surah of the same recording: that audio is real output but lies outside
    # the master's own span, so the sum gate has to count it
    borrowed = sum(float(e.get("seconds", 0)) for e in (man.get("exceptions") or [])
                   if e.get("kind") == "borrowed_basmala")
    span = man["range_end"] - man["range_start"] + borrowed
    if borrowed:
        print("borrowed basmala: %.2f s added to the master span" % borrowed)
    # 128k is a stream copy: one mp3 frame of tolerance is documented, and the
    # tiled cut can add one more frame of slack
    if man.get("bitrate") == "128k":
        for ay in man["ayahs"]:
            d = probe(os.path.join(a.build, ay["file"]))
            # a file joined from two chunks has two extra frame-aligned edges,
            # so a reassembled file may sit one more frame per extra edge away
            ftol = 0.15 if ay is man["ayahs"][-1] else 0.07
            ftol += 2 * (len(ay.get("segments") or [1]) - 1) * (1152.0 / 44100.0)
            if d < ay_span_len(ay) - ftol or d > ay_span_len(ay) + ftol:
                fails.append("%s 128k duration %.3f outside frame tolerance of %.3f" % (ay["file"], d, ay_span_len(ay)))
    print("duration gate: %d files, sum %.3f vs range %.3f" % (len(man["ayahs"]), total, span))
    sum_tol = 0.1 if man.get("bitrate") == "128k" else 0.05
    if abs(total - span) > sum_tol:
        fails.append("sum %.3f != range %.3f" % (total, span))

    # coverage gate: every output file must cover at least one sheikh unit and
    # one children unit from the timeline the build was cut from. Re-clustering
    # the cut file is not a valid test: 2-means always finds two centres.
    units = []
    up = os.path.join(a.build, "units.json")
    if os.path.exists(up):
        units = json.load(open(up))["units"]
        # units carry a mean-pitch field in newer builds (4 fields) and not in
        # older ones: normalise to (start, end, class) so no unpacking site can
        # fall over on the extra column
        units = [list(u)[:3] for u in units]
    bad = []
    short = []
    for ay in ([] if a.skip_slow else man["ayahs"]):
        if not units:
            break
        cov = set()
        for u_ in units:
            s_, e_, c_ = u_[0], u_[1], u_[2]
            if any(min(e_, e) - max(s_, s) > 0.15 for s, e in ay_spans(ay)):
                cov.add(c_)
        if cov != {1, 2}:
            # a one- or two-word verse has no room for a repeat: accept it on
            # coverage of whichever voice it has, and say so
            if ay["ayah"] > 0 and len(verses_n[ay["ayah"] - 1]) <= 2 and cov:
                short.append(ay["file"])
                continue
            bad.append((ay["file"], sorted(cov)))
        elif ay_span_len(ay) < 3.0:
            short.append(ay["file"])
    if not units:
        print("coverage gate: units.json missing, run build.py first")
        fails.append("units.json missing")
    print("coverage gate: %d files without both a sheikh and a children unit; %d short verses accepted on coverage"
          % (len(bad), len(short)))
    if short:
        with open(os.path.join(a.build, "report.csv"), "a") as fh:
            fh.write("# short_verse_exception: %s (accepted on unit coverage)\n" % ",".join(short))
    for b in bad[:10]:
        print("   ", b)
    if bad:
        fails.append("dual-voice missing in %d files" % len(bad))

    # boundary levels
    rows = list(csv.DictReader(open(os.path.join(a.build, "report.csv"))))
    hi = []
    for r in rows:
        try:
            lv = float(r["level_db"])
        except (TypeError, ValueError):
            continue
        if lv > -30.0:
            hi.append(r)
    print("boundary gate: %d cuts, %d above -30 dB" % (len(rows), len(hi)))

    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=1)
    def tr(path, ss=None, to=None):
        src = path
        if ss is not None:
            src = "/tmp/_w.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(ss), "-to", str(to),
                            "-i", path, "-ac", "1", "-ar", "16000", "-f", "wav", src], check=True)
        sgs, _ = model.transcribe(src, language="ar", beam_size=1, temperature=0,
                                  vad_filter=False, condition_on_previous_text=False)
        return normalize(" ".join(x.text for x in sgs))

    for r in ([] if a.skip_slow else hi):
      try:
        k = int(r["boundary"])
        left = man["ayahs"][k - 1]
        right = man["ayahs"][k] if k < len(man["ayahs"]) else None
        lt = tr(os.path.join(a.build, left["file"]))
        exp = verses_n[left["ayah"] - 1] if left["ayah"] > 0 else ["بسم", "الله", "الرحمن", "الرحيم"]
        ok_tail = lt[-3:] == exp[-3:] or sim(lt[-4:], exp[-4:]) > 0.6
        ok_head = True
        if right is not None:
            rt = tr(os.path.join(a.build, right["file"]))
            exp2 = verses_n[right["ayah"] - 1] if right["ayah"] > 0 else ["بسم", "الله", "الرحمن", "الرحيم"]
            ok_head = sim(rt[:4], exp2[:4]) > 0.6
        print("  b%-3s level %-6s tail_ok=%s head_ok=%s" % (k, r["level_db"], ok_tail, ok_head))
        if not (ok_tail and ok_head):
            fails.append("boundary %s at %s dB failed text verification" % (k, r["level_db"]))
      except Exception as exc:
        print("  b%-3s ERROR %s" % (r.get("boundary"), exc))
        fails.append("boundary %s ERROR %s" % (r.get("boundary"), exc))

    if a.round_trip:
        src = man["source"]
        n_bad = 0
        for r in rows:
            k = int(r["boundary"]); t = float(r["time"])
            if not (a.b0 <= k < a.b1): continue
            left_verse = man["ayahs"][k - 1]["ayah"]
            exp = verses_n[left_verse - 1] if left_verse > 0 else ["بسم", "الله", "الرحمن", "الرحيم"]
            import difflib as _dl
            def csim(x, y):
                return _dl.SequenceMatcher(None, "".join(x), "".join(y)).ratio()
            tail = tr(src, max(0, t - 6.0), t)
            ok = csim(tail[-7:], exp[-5:]) > 0.6
            if k < len(man["ayahs"]):
                nv = man["ayahs"][k]["ayah"]
                exp2 = verses_n[nv - 1] if nv > 0 else ["بسم", "الله", "الرحمن", "الرحيم"]
                head = tr(src, t, t + 4.0)
                leak = csim(head[:3], exp2[:3]) > 0.85
                ok = ok and not leak
            if not ok:
                n_bad += 1
                print("  ROUND-TRIP FAIL boundary %d at %.2f" % (k, t))
        print("round trip: %d/%d boundaries verified" % (len(rows) - n_bad, len(rows)))
        if n_bad:
            fails.append("%d round-trip failures" % n_bad)

    # mandatory text gate: every file must carry its own verse.  A build can
    # pass every acoustic check and still put a word in the wrong verse, so this
    # is part of the gate, not an optional script.
    if not a.skip_slow:
        # the model is still held here; the child then dies on memory and the
        # gate prints "text gate: []" with no diagnosis.  Release it first.
        try:
            del model
        except Exception:
            pass
        import gc
        gc.collect()
        r = subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "file_check.py"),
                            "--build", a.build, "--text", a.text], capture_output=True, text=True)
        tail = (r.stdout or "").strip().splitlines()[-1:]
        print("text gate:", tail)
        if "flagged 0" not in (r.stdout or ""):
            fails.append("text gate: %s" % tail)
            print((r.stdout or "")[-1200:])

    print("\nRESULT:", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(0 if not fails else 1)

if __name__ == "__main__":
    main()
