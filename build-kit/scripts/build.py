#!/usr/bin/env python3
"""Build one surah of the teacher mushaf (sheikh + children's repetition) into
one mp3 per verse.

    python3 build.py --surah 78 --audio src/078.mp3 --text uthmani.json --out out/078

Each output file holds the whole teaching unit of one verse: the sheikh's
recitation, then the children repeating it.  The cut between two files is the
silence after the children's last repetition, never the gap between the sheikh
and the children.
"""
import argparse, csv, difflib, json, os, re, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segment as seg

AR_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640\u06df\u06e0-\u06e8\u06ea-\u06ed]")
BASMALA_TOKENS = ["بسم", "الله", "الرحمن", "الرحيم"]
ISTIADHA_HINT = ["اعوذ", "بالله", "الشيطان", "الرجيم"]


def normalize(text):
    t = AR_DIACRITICS.sub("", text)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\u0621-\u064a ]", " ", t)
    return [w for w in t.split() if w and not w.isdigit()]


def sim(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def decode_wav(src, dst, sr, ac):
    """Decode once, and trust the stored wav only if it is really the whole
    master.  A truncated decode used to survive because the file existed: a
    3044 s master left a wav that 211 of 287 files were cut from as 466-byte
    stubs."""
    ok = False
    if os.path.exists(dst):
        try:
            import wave as _w
            w_ = _w.open(dst)
            n_ = w_.getnframes(); fr_ = w_.getframerate() or sr
            w_.close()
            dur = n_ / float(fr_)
            want = 0.0
            try:
                want = float(subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip() or 0)
            except Exception:
                want = 0.0
            ok = (dur > 1.0 and os.path.getsize(dst) > 1024
                  and (want <= 0 or dur > want * 0.98))
        except Exception:
            ok = False
        if not ok:
            print("stale/short wav (%s) - decoding again" % dst)
            os.remove(dst)
    if not ok:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", str(ac),
                        "-ar", str(sr), "-f", "wav", dst], check=True)
    return dst


def frame_db(path, sr=16000):
    """RMS per 10 ms frame, read in blocks: a 4-hour master is about 1 GB as
    float32 and loading it whole is what killed builds with OOM.  The block
    boundaries are whole multiples of the hop, so the values are identical."""
    import wave
    w = wave.open(path)
    hop = int(sr * 0.010)
    per_block = hop * 600
    out = []
    while True:
        raw = w.readframes(per_block)
        if not raw:
            break
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        m = len(x) // hop
        if m:
            fr = x[:m * hop].reshape(m, hop)
            out.append(20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-12))
    w.close()
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def segment_file(wav16, duration, chunk_s=600.0, overlap=2.0):
    """Segment long files in chunks so the whole wav never sits in RAM."""
    if duration <= 900:
        return seg.segment(wav16)
    units = []
    adult, kid = [], []
    t = 0.0
    while t < duration - 1.0:
        end = min(duration, t + chunk_s + overlap)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.2f" % t, "-to", "%.2f" % end,
                        "-i", wav16, "-f", "wav", "/tmp/_chunk.wav"], check=True)
        r = seg.segment("/tmp/_chunk.wav")
        adult.append(r["adult_hz"]); kid.append(r["kid_hz"])
        for u_ in r["units"]:
            s_, e_, c = u_[0], u_[1], u_[2]
            f_ = u_[3] if len(u_) > 3 else 0.0
            s2, e2 = s_ + t, e_ + t
            if units and units[-1][2] == c and s2 - units[-1][1] < 0.5:
                units[-1][1] = e2
            else:
                units.append([s2, e2, c, f_])
        t += chunk_s
    return dict(duration=duration, adult_hz=round(float(np.median(adult)), 1),
                kid_hz=round(float(np.median(kid)), 1),
                units=[[round(u[0], 2), round(u[1], 2), int(u[2])] + ([u[3]] if len(u) > 3 else [])
                       for u in units])


def transcribe_units(wav16, units, cache, model_name="small"):
    """ASR every unit once; cache by index so re-runs are free."""
    done = {}
    if os.path.exists(cache):
        for line in open(cache):
            try:
                r = json.loads(line)
                done[r["i"]] = r
            except Exception:
                pass
    todo = [i for i in range(len(units)) if i not in done]
    if todo:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=1)
        f = open(cache, "a")
        for i in todo:
            s, e, c = units[i][0], units[i][1], units[i][2]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(max(0, s - 0.15)),
                            "-to", str(e + 0.15), "-i", wav16, "-f", "wav", "/tmp/_u.wav"], check=True)
            segs, _ = model.transcribe("/tmp/_u.wav", language="ar", beam_size=1, temperature=0,
                                       word_timestamps=False, vad_filter=False,
                                       condition_on_previous_text=False)
            txt = " ".join(x.text.strip() for x in segs).strip()
            if len(normalize(txt)) < 2:
                # a unit with no usable transcript breaks the alignment: read it
                # again with a wider beam before giving up on it
                segs, _ = model.transcribe("/tmp/_u.wav", language="ar", beam_size=5, temperature=0,
                                           word_timestamps=False, vad_filter=False,
                                           condition_on_previous_text=False)
                txt = " ".join(x.text.strip() for x in segs).strip()
            r = dict(i=i, start=s, end=e, cls=c, text=txt)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            done[i] = r
        f.close()
    return [done[i] for i in range(len(units))]


_WORD_MODEL = None


def _model():
    global _WORD_MODEL
    if _WORD_MODEL is None:
        from faster_whisper import WhisperModel
        _WORD_MODEL = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)
    return _WORD_MODEL


def word_times(wav16, s, e):
    a = max(0.0, s - 0.1)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % a, "-to", "%.3f" % (e + 0.1),
                    "-i", wav16, "-f", "wav", "/tmp/_wt.wav"], check=True)
    sgs, _ = _model().transcribe("/tmp/_wt.wav", language="ar", beam_size=1, temperature=0,
                                 word_timestamps=True, vad_filter=False,
                                 condition_on_previous_text=False)
    out = []
    for sg in sgs:
        for w in sg.words:
            out.append((w.word.strip(), a + w.start, a + w.end))
    return out


def internal_cut(wav16, unit_start, unit_end, next_tokens):
    """The sheikh sometimes runs the tail of one verse straight into the head of
    the next inside a single unit.  Find where the next verse's first word
    starts, from word timestamps, and return a cut just before it."""
    if not next_tokens:
        return None
    words = word_times(wav16, unit_start, unit_end)
    if len(words) < 3:
        return None
    toks = []
    for w, a, b in words:
        n = normalize(w)
        toks.append(n[0] if n else "")
    first = next_tokens[0]
    for i in range(1, len(toks)):
        if toks[i] and (toks[i] == first or first in toks[i]):
            t = words[i][1] - 0.06
            if unit_start + 0.25 < t < unit_end - 0.25:
                return t
    return None


def reclassify_units(units, asr, adult_hz):
    """Ambiguous short units between the two voices.

    A unit that is short, has no transcript even at beam 5, and sits clearly
    above the sheikh's centre is not the sheikh: it is the tail of the
    children's repeat, or breath over it.  Left as "adult" it opens a phantom
    verse and drags the whole DP.  Below 1.15x the sheikh's centre and still
    empty, it is unvoiced: drop it and let its neighbour keep the time.
    """
    out, out_asr, dropped = [], [], 0
    for i, u in enumerate(units):
        dur = u[1] - u[0]
        hz = u[3] if len(u) > 3 else 0.0
        empty = len(asr[i]["text"].split()) < 2 if i < len(asr) else True
        if u[2] == 1 and dur < 5.0 and empty and hz and adult_hz:
            if hz > 1.15 * adult_hz:
                u = (u[0], u[1], 2) + tuple(u[3:])
            else:
                dropped += 1
                if out:
                    out[-1] = (out[-1][0], u[1]) + tuple(out[-1][2:])
                continue
        out.append(u)
        out_asr.append(asr[i] if i < len(asr) else {"text": ""})
    if dropped:
        print("reclassified: %d short empty units dropped as unvoiced" % dropped)
    return out, out_asr


def group_units(units, asr):
    """Turn the alternating A/K unit list into teaching blocks.

    A block is one or more sheikh chunks (consecutive A units) plus the
    children's repetition that follows them, if any.
    """
    blocks = []
    i = 0
    while i < len(units):
        if units[i][2] != 1:
            # a children unit that opens the list (or follows another children
            # unit) belongs to the repeat of the block before it
            if blocks:
                blocks[-1]["kids"].append(i)
                blocks[-1]["end"] = units[i][1]
            i += 1
            continue
        j = i
        adult = [i]
        while j + 1 < len(units) and units[j + 1][2] == 1:
            j += 1
            adult.append(j)
        kids = []
        k = j + 1
        if k < len(units) and units[k][2] == 2:
            kids.append(k)
        # an "adult" unit with no transcript that follows a repeat is almost
        # always the tail of that repeat misclassified by pitch: keep it with
        # the previous block instead of opening a phantom verse
        if len(adult) == 1 and not kids and blocks and len(asr[adult[0]]["text"].split()) < 2:
            blocks[-1]["kids"].append(adult[0])
            blocks[-1]["end"] = units[adult[0]][1]
            i = j + 1
            continue
        blocks.append(dict(adult=adult, kids=kids, start=units[i][0],
                           end=units[kids[-1]][1] if kids else units[adult[-1]][1]))
        i = j + 1
    return blocks


def align_explicit(blocks, texts):
    """Assign every block to one verse by best text match, then enforce the
    order.  Any violation is a hard failure: the caller must see it, not have it
    repaired silently."""
    V = len(texts)
    assign = []
    for b in blocks:
        if not b["tok"]:
            assign.append(None)
            continue
        sc = [sim(b["tok"], t) for t in texts]
        assign.append(int(np.argmax(sc)) + 1)
    # empty blocks follow their neighbour
    for i, a in enumerate(assign):
        if a is None:
            prev = next((assign[j] for j in range(i - 1, -1, -1) if assign[j]), None)
            nxt = next((assign[j] for j in range(i + 1, len(assign)) if assign[j]), None)
            assign[i] = prev or nxt or 1
    # monotone
    for i in range(1, len(assign)):
        if assign[i] < assign[i - 1]:
            assign[i] = assign[i - 1]
    seen = set(assign)
    missing = [v for v in range(1, V + 1) if v not in seen]
    if missing:
        raise SystemExit("EXPLICIT_MAP FAIL: verses with no block: %s" % missing[:10])
    if assign[0] != 1:
        raise SystemExit("EXPLICIT_MAP FAIL: first block assigned to verse %d" % assign[0])
    groups = []
    for i, v in enumerate(assign):
        if groups and groups[-1]["verse"] == v:
            groups[-1]["blocks"].append(i)
        else:
            groups.append(dict(verse=v, blocks=[i], sim=round(sim(blocks[i]["tok"], texts[v - 1]), 3)))
    return groups


def cov_sim(btok, vtok):
    """How much of the verse's word sequence the block carries, in order."""
    if not btok or not vtok:
        return 0.0
    sm = difflib.SequenceMatcher(None, btok, vtok, autojunk=False)
    lcs = sum(m.size for m in sm.get_matching_blocks())
    return lcs / float(len(vtok))


def align_blocks(blocks, texts, min_cov=0.25):
    """DP: assign consecutive blocks to consecutive verses (1..3 blocks per verse)."""
    C, V = len(blocks), len(texts)
    if C < V:
        raise SystemExit("fewer blocks (%d) than verses (%d)" % (C, V))
    tok = [normalize(" ".join(b["text"] for b in blocks[i:i + 1])) for i in range(C)]
    for b, t in zip(blocks, tok):
        b["tok"] = t
    INF = 1e9
    kmax = min(14, max(1, C - V + 2))
    dp = [[INF] * (V + 1) for _ in range(C + 1)]
    back = [[None] * (V + 1) for _ in range(C + 1)]
    dp[0][0] = 0.0
    for c in range(1, C + 1):
        for v in range(1, V + 1):
            for k in range(1, kmax + 1):
                if c - k < 0 or dp[c - k][v - 1] >= INF:
                    continue
                # per-block similarity, not the concatenation: a single garbage
                # block inside a group must not drag the whole verse's score
                sc = [cov_sim(blocks[x]["tok"], texts[v - 1]) for x in range(c - k, c)]
                s = sum(sc) / len(sc)
                # the best-matching block identifies the verse; the rest of the
                # group are the children's repeats of it, which ASR renders
                # badly.  Summing every block's similarity made a verse pay for
                # each repeat it owns, so the DP pushed repeats onto the next
                # verse (020: verse 10 is taught in two chunks and lost one).
                # extras (the children's repeats of the same verse) are cheap
                # but not free: a block that does not match the verse at all
                # must not be absorbed just because some neighbour matches
                miss = sorted(1.0 - x for x in sc)
                cost = dp[c - k][v - 1] + miss[0] + 0.5 * sum(miss[1:]) + 0.02 * (k - 1)
                if cost < dp[c][v]:
                    dp[c][v] = cost
                    back[c][v] = (k, s)
    if dp[C][V] >= INF:
        raise SystemExit("no alignment covers all blocks and verses")
    out = []
    c, v = C, V
    while v > 0:
        k, s = back[c][v]
        out.append(dict(verse=v, blocks=list(range(c - k, c)), sim=round(s, 3)))
        c -= k
        v -= 1
    out.reverse()
    return out


def speech_offset(db, t, direction, thr):
    """Nearest frame below thr walking from time t."""
    i = int(t / 0.010)
    i = max(0, min(len(db) - 1, i))
    if direction < 0:
        while i > 0 and db[i] > thr:
            i -= 1
    else:
        while i < len(db) - 1 and db[i] > thr:
            i += 1
    return i * 0.010


def boundary_between(db, t_left, t_right):
    """Cut after the children's last repeat, in real silence.

    t_left is the end of the last children unit of the verse + 0.05, so the cut
    can never land inside the verse.  The pitch classifier can stretch a unit
    past its real end (up to ~80 ms), which can leave an empty or loud window;
    the search then walks back in 150 ms steps before giving up and returning
    the quietest frame for text review.
    """
    for back in (0.0, 0.15, 0.35):
        for thr in (-35.0, -32.0):
            r = _cut_in(db, t_left - back, t_right, thr)
            if r is not None:
                return r
    for thr in (-35.0, -32.0):
        r = _cut_widest(db, t_left - 0.35, t_right + 1.0, thr)
        if r is not None:
            return r
    i0 = max(0, int(np.ceil((t_left - 0.35) / 0.010)))
    i1 = min(len(db), int(np.floor((t_right + 0.2) / 0.010)))
    if i1 <= i0:
        t = (t_left + t_right) / 2
        return t, float(db[min(len(db) - 1, int(t / 0.010))])
    seg = db[i0:i1]
    k = np.ones(3) / 3
    sm = np.convolve(seg, k, mode="same")
    j = int(np.argmin(sm))
    return (i0 + j) * 0.010, float(seg[j])


def _cut_widest(db, t_left, t_right, thr):
    """Widest silence anywhere in the gap: the last resort when every window
    after the children's unit is empty or loud."""
    i0 = max(0, int(np.ceil(t_left / 0.010)))
    i1 = min(len(db), int(np.floor(t_right / 0.010)))
    if i1 <= i0:
        return None
    seg = db[i0:i1]
    quiet = seg < thr
    best = None
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j0 = i
            while j0 < len(quiet) and quiet[j0]:
                j0 += 1
            if (j0 - i) >= 4 and (best is None or (j0 - i) > (best[1] - best[0])):
                best = (i, j0)
            i = j0
        else:
            i += 1
    if best is None:
        return None
    j = (best[0] + best[1]) // 2
    return (i0 + j) * 0.010, float(seg[j])


def _cut_in(db, t_left, t_right, thr):
    i0 = max(0, int(np.ceil(t_left / 0.010)))
    i1 = min(len(db), int(np.floor(t_right / 0.010)))
    if i1 <= i0:
        return None
    seg = db[i0:i1]
    quiet = seg < thr
    last = None
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j0 = i
            while j0 < len(quiet) and quiet[j0]:
                j0 += 1
            if (j0 - i) >= 4:
                last = (i, j0)
            i = j0
        else:
            i += 1
    if last is None:
        return None
    j = (last[0] + last[1]) // 2
    return (i0 + j) * 0.010, float(seg[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--model", default="small")
    ap.add_argument("--limit-seconds", type=float, default=0)
    ap.add_argument("--explicit-map", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    work = args.work or os.path.join(args.out, "_work")
    os.makedirs(work, exist_ok=True)

    wav16 = decode_wav(args.audio, os.path.join(work, "a16.wav"), 16000, 1)
    wav44 = decode_wav(args.audio, os.path.join(work, "a44.wav"), 44100, 1)

    units_path = os.path.join(work, "units.json")
    if os.path.exists(units_path):
        segres = json.load(open(units_path))
    else:
        import wave as _w
        _wf = _w.open(wav16); _dur = _wf.getnframes() / _wf.getframerate(); _wf.close()
        segres = segment_file(wav16, _dur)
        json.dump(segres, open(units_path, "w"), ensure_ascii=False)
    units = [tuple(u) for u in segres["units"]]
    # final classification pass: the two voices are a fixed ~2x apart, so a unit
    # whose own pitch sits inside one cluster is that voice whatever the frame
    # vote said (children units were being called sheikh)
    fixed = 0
    a_hz, k_hz = segres["adult_hz"], segres["kid_hz"]
    for idx, u in enumerate(units):
        if len(u) < 4 or not u[3]:
            continue
        f = u[3]
        if abs(f - k_hz) <= 0.15 * k_hz and u[2] != 2:
            units[idx] = (u[0], u[1], 2) + tuple(u[3:])
            fixed += 1
        elif abs(f - a_hz) <= 0.15 * a_hz and u[2] != 1:
            units[idx] = (u[0], u[1], 1) + tuple(u[3:])
            fixed += 1
    if fixed:
        print("reclassified %d unit(s) by their own mean pitch" % fixed)
    print("adult %.0f kids %.0f units %d" % (segres["adult_hz"], segres["kid_hz"], len(units)))

    asr = transcribe_units(wav16, units, os.path.join(work, "asr_units.jsonl"), args.model)
    units, asr = reclassify_units(units, asr, segres["adult_hz"])
    blocks = group_units(units, asr)
    for b in blocks:
        b["text"] = " ".join(asr[i]["text"] for i in b["adult"])
    print("blocks", len(blocks))

    texts = json.load(open(args.text))[str(args.surah)]["ayahs"]
    texts_n = [normalize(t) for t in texts]
    if args.surah != 1 and texts_n[0][:4] == BASMALA_TOKENS:
        texts_n[0] = texts_n[0][4:]

    # opening units: isti'adha and/or basmala are not verses
    start_block = 0
    lead = []
    for idx in range(min(2, len(blocks))):
        toks = normalize(blocks[idx]["text"])
        hits = sum(1 for w in BASMALA_TOKENS if w in toks[:5])
        is_bas = (sim(toks, BASMALA_TOKENS) > 0.6 or toks[:3] == BASMALA_TOKENS[:3]
                  or toks[:2] == ["بسم", "الله"] or hits >= 2)
        is_ist = sum(1 for w in ISTIADHA_HINT if w in toks) >= 2
        if is_bas and args.surah != 1:
            lead.append((idx, "basmala"))
        elif is_ist:
            lead.append((idx, "istiadha"))
        else:
            break
    start_block = len(lead)

    body = blocks[start_block:]
    # A merge in merge.json means the recording teaches two verses as one unit:
    # there is no block for the second verse at all.  Aligning to the raw verse
    # list forces a block onto it and pushes every following verse down by one
    # (020: verses 2..12 all held the previous verse).  Align to the merged
    # targets instead, then map the labels back.
    merges0 = []
    mp0 = os.path.join(work, "merge.json")
    if os.path.exists(mp0):
        merges0 = [list(m) for m in json.load(open(mp0)).get("merges", [])]
    skip_v = {m[1] for m in merges0 if len(m) > 1}
    targets = []
    for v in range(1, len(texts_n) + 1):
        if v in skip_v:
            continue
        pair = next((m for m in merges0 if m[0] == v), None)
        if pair:
            targets.append([v, texts_n[v - 1] + texts_n[pair[1] - 1], pair])
        else:
            targets.append([v, texts_n[v - 1], None])
    ttexts = [t[1] for t in targets]
    if merges0:
        print("aligning to %d targets (%d verses, merges %s)" % (len(targets), len(texts_n), merges0))
    if args.explicit_map:
        for b in body:
            b["tok"] = normalize(b["text"])
        ex = align_explicit(body, ttexts)
        al = [dict(verse=g["verse"], blocks=g["blocks"], sim=g["sim"]) for g in ex]
        print("explicit map: %d blocks -> %d verses" % (len(body), len(targets)))
    else:
        al = align_blocks(body, ttexts)
    for a_ in al:
        a_["ti"] = a_["verse"]
        lab, _, pair = targets[a_["verse"] - 1]
        a_["verse"] = lab
        if pair:
            a_["merged"] = pair
    if os.environ.get("DBG_ALIGN"):
        weak = [(a_["verse"], round(max(cov_sim(body[i]["tok"], ttexts[a_["ti"] - 1]) for i in a_["blocks"]), 2))
                for a_ in al]
        low = [w for w in weak if w[1] < 0.30]
        print("WEAK_TARGETS %d: %s" % (len(low), low[:40]))
        for a_ in al:
            if 1 <= a_["verse"] <= 12:
                bs = [body[i] for i in a_["blocks"]]
                print("  v%-3d blk %s %.2f-%.2f sim=%.2f | %s" % (
                    a_["verse"], a_["blocks"], bs[0]["start"], bs[-1]["end"], a_["sim"],
                    " || ".join(b["text"][:28] for b in bs)))
    # a block whose transcript came back empty cannot be judged by text; the DP
    # still places it, but the build says so instead of hiding it
    empty = [i for i, b in enumerate(body) if len(b["tok"]) == 0]
    if empty:
        print("NEEDS_MAP: %d block(s) with an empty transcript at %s" % (
            len(empty), [round(body[i]["start"], 1) for i in empty]))
        for a_ in al:
            if any(i in a_["blocks"] for i in empty):
                a_["needs_map"] = True
    print("aligned %d blocks to %d targets; min sim %.2f" %
          (len(body), len(targets), min(a["sim"] for a in al)))

    db = frame_db(wav16)
    thr = float(np.percentile(db, 60)) - 15.0
    # the master's own duration, not the 16 kHz decode length: the resampler
    # pads the last frame, and a padded range_end makes the last 128k file
    # (a stream copy) fall short of its duration gate
    duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "csv=p=0", args.audio],
                                    capture_output=True, text=True).stdout.strip())
    duration = min(duration, len(db) * 0.010)

    # verse groups -> [start_time, end_time]
    groups = []
    for a in al:
        bs = [body[i] for i in a["blocks"]]
        groups.append(dict(verse=a["verse"], sim=a["sim"],
                           start=bs[0]["start"], end=bs[-1]["end"],
                           adult_start=bs[0]["start"], adult_end=units[bs[0]["adult"][-1]][1],
                           kids_start=units[bs[-1]["kids"][0]][0] if bs[-1]["kids"] else None,
                           kids_end=units[bs[-1]["kids"][-1]][1] if bs[-1]["kids"] else None,
                           blocks=[i + start_block for i in a["blocks"]],
                           body_blocks=list(a["blocks"]), needs_map=a.get("needs_map")))

    for g in groups:
        # cut after the children's repeat of the verse's LAST block.  A trailing
        # sheikh-only block is not trusted here: when the DP hands one over from
        # the next verse, using its end moves the cut inside that verse (021).
        lb = body[g["body_blocks"][-1]]
        ke = [units[lb["kids"][-1]][1]] if lb["kids"] else []
        g["cut_from"] = (max(ke) - 0.08) if ke else g["end"]
    # a pinned time inside a group means that group holds two verses: split it
    # there and shift the labels of the groups that follow (the pin fixes the
    # numbering; a merge below may then join them into one file again)
    split_pins = set()
    pin_path0 = os.path.join(work, "pinned.json")
    if os.path.exists(pin_path0):
        pins = json.load(open(pin_path0))
        V = len(targets)
        for k in sorted(pins, key=lambda x: float(pins[x]["time"])):
            if pins[k].get("no_split"):
                continue
            t = float(pins[k]["time"])
            for gi, g in enumerate(groups):
                if g["start"] < t < g["end"] - 0.2:
                    newg = dict(g); newg["start"] = t; newg["verse"] = g["verse"] + 1
                    g["end"] = t
                    groups.insert(gi + 1, newg)
                    for gg in groups[gi + 2:]:
                        gg["verse"] += 1
                    print("pinned split inside verse %d at %.2f" % (g["verse"], t))
                    split_pins.add(k)
                    break
        while len(groups) > V:
            last = groups.pop()
            groups[-1]["end"] = max(groups[-1]["end"], last["end"])
            print("merged the final two groups (last verse was recited in two parts)")

    # merged verses: the recording teaches two verses as one unit (the sheikh
    # ran verse A into verse B and the children repeated only B).  merge.json:
    # {"merges": [[1, 2]]} -> one file for both verses.
    merges = []
    mp = os.path.join(work, "merge.json")
    if os.path.exists(mp):
        merges = [list(m) for m in json.load(open(mp)).get("merges", [])]
        for pair in merges:
            a, b = pair[0], pair[1]
            if any(g.get("merged") == pair for g in groups):
                print("merged verses %s already one target" % pair)
                continue
            ga = next((g for g in groups if g["verse"] == a), None)
            gb = next((g for g in groups if g["verse"] == b), None)
            if ga is None or gb is None:
                print("MERGE_BLOCKS %s: verse not found" % pair)
                continue
            ga["end"] = max(ga["end"], gb["end"])
            ga["cut_from"] = max(ga["cut_from"], gb["cut_from"])
            ga["merged"] = list(pair)
            groups = [g for g in groups if g["verse"] != b]
            print("merged verses %s into one file (%.2f-%.2f)" % (pair, ga["start"], ga["end"]))

    # a block that runs into the next verse needs a cut inside the unit
    forced = {}
    for i, g in enumerate(groups):
        if i + 1 >= len(groups):
            continue
        lb = body[g["body_blocks"][-1]]
        nv = groups[i + 1]["verse"]
        cur = texts_n[g["verse"] - 1]
        nxt = texts_n[nv - 1]
        # the block must *end* on the current verse's last word and carry the
        # next verse's opening; anything else is not a join, it is a mapping
        # question and must be reported, never cut
        bt = lb["tok"]
        if len(bt) < 3 or not cur or not nxt:
            continue
        if bt[-1] != cur[-1]:
            continue
        # the next verse's opening must appear as a run near the end of the
        # block: a single common word ("إن", "ولئن") is not evidence of a join
        need = nxt[:2] if len(nxt) >= 2 else nxt
        pos = None
        for j in range(len(bt) - len(need), max(0, int(len(bt) * 0.5)) - 1, -1):
            if bt[j:j + len(need)] == need:
                pos = j
                break
        if pos is None:
            continue
        t = internal_cut(wav16, lb["start"], lb["end"], nxt)
        if not t:
            g["needs_map"] = True
            print("NEEDS_MAP: verse %d block %.2f-%.2f joins verse %d but no safe split"
                  % (g["verse"], lb["start"], lb["end"], nv))
            continue
        # verify the split against the transcripts of the two halves
        left = [w for w, a, b in word_times(wav16, lb["start"], t) ]
        right = [w for w, a, b in word_times(wav16, t, lb["end"])]
        lt = [x for w in left for x in normalize(w)]
        rt = [x for w in right for x in normalize(w)]
        if not lt or not rt or sim(lt[-4:], cur[-4:]) < 0.5 or sim(rt[:4], nxt[:4]) < 0.5:
            g["needs_map"] = True
            print("NEEDS_MAP: verse %d split at %.2f did not verify" % (g["verse"], t))
            continue
        forced[i] = t
        print("internal cut for verse %d at %.2f (block %.2f-%.2f) verified" % (g["verse"], t, lb["start"], lb["end"]))

    # boundaries: one cut after every group, in order
    seq_groups = []
    if lead and args.surah not in (1, 9):
        _lb = blocks[len(lead) - 1]
        seq_groups.append(dict(verse=0, start=blocks[0]["start"], end=_lb["end"],
                               cut_from=units[_lb["kids"][-1]][1] if _lb["kids"] else _lb["end"],
                               sim=None, adult_start=blocks[0]["start"], adult_end=None,
                               kids_start=None, kids_end=None))
    seq_groups += groups
    bounds = []
    for i in range(len(seq_groups) - 1):
        gi = i - (1 if (lead and args.surah not in (1, 9)) else 0)
        if gi in forced:
            t = forced[gi]
            lvl = float(db[min(len(db) - 1, int(t / 0.010))])
        else:
            t, lvl = boundary_between(db, seq_groups[i]["cut_from"] + 0.05, seq_groups[i + 1]["start"] + 0.05)
        bounds.append((t, lvl))
    # the last file must run to the end of the master: stopping at the last
    # unit + 0.45 s cut the final word of the surah in several builds
    # pinned boundaries: a human-checked time for a cut the automatic search
    # cannot place (a verse the sheikh runs into the next one).  File is
    # _work/pinned.json: {"<boundary number 1-based>": {"time": s, "reason": "..."}}
    pin_path = os.path.join(work, "pinned.json")
    pinned = {}
    if os.path.exists(pin_path):
        pinned = json.load(open(pin_path))
        for k, v in pinned.items():
            if k in split_pins:
                continue
            i = int(k) - 1
            if 0 <= i < len(bounds):
                bounds[i] = (float(v["time"]), float(db[min(len(db) - 1, int(float(v["time"]) / 0.010))]))
                print("pinned boundary %s at %.2f (%s)" % (k, float(v["time"]), v.get("reason", "")[:60]))

    last_end = duration
    if seq_groups[-1]["end"] > last_end:
        last_end = seq_groups[-1]["end"]

    # ---- cut
    entries = []
    prev = 0.0
    for i, g in enumerate(seq_groups):
        end = bounds[i][0] if i < len(bounds) else last_end
        name = "%03d_%03d.mp3" % (args.surah, g["verse"])
        e = dict(ayah=g["verse"], file=name, start=prev, end=end)
        if g["verse"] == 0:
            e["content"] = "+".join(k for _, k in lead)
        entries.append(e)
        prev = end

    for e in entries:
        dur = e["end"] - e["start"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % e["start"],
                        "-to", "%.3f" % e["end"], "-i", wav44, "-ac", "1", "-ar", "44100",
                        "-b:a", args.bitrate, os.path.join(args.out, e["file"])], check=True)
        e["duration"] = round(dur, 3)

    manifest = dict(surah=args.surah, ayah_count=len(texts), bitrate=args.bitrate,
                    merge_blocks=merges if merges else None,
                    channels=1, sample_rate=44100, source=os.path.abspath(args.audio),
                    teacher_repeat=True, pitch_adult_hz=segres["adult_hz"],
                    pitch_kids_hz=segres["kid_hz"], units=len(units), blocks=len(blocks),
                    range_start=0.0, range_end=round(last_end, 3),
                    ayahs=[])
    for e in entries:
        rec = dict(ayah=e["ayah"], file=e["file"], start=round(e["start"], 3),
                   end=round(e["end"], 3), duration=e["duration"])
        if "content" in e:
            rec["content"] = e["content"]
        else:
            g = next(x for x in groups if x["verse"] == e["ayah"])
            rec["sim"] = g["sim"]
            if g.get("merged"):
                rec["merged_verses"] = g["merged"]
            if g.get("needs_map"):
                rec["needs_map"] = True
            rec["sheikh"] = [round(g["adult_start"], 2), round(g["adult_end"], 2)]
            if g["kids_start"]:
                rec["kids"] = [round(g["kids_start"], 2), round(g["kids_end"], 2)]
        manifest["ayahs"].append(rec)
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    # unit timeline kept next to the build: the gates judge every output file
    # against these units instead of re-clustering the cut file
    json.dump({"duration": round(duration, 3), "adult_hz": segres["adult_hz"],
               "kid_hz": segres["kid_hz"],
               "units": [[round(u[0], 2), round(u[1], 2), int(u[2])] + ([u[3]] if len(u) > 3 else []) for u in units]},
              open(os.path.join(args.out, "units.json"), "w"), ensure_ascii=False)

    with open(os.path.join(args.out, "report.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["boundary", "time", "level_db", "silence_s", "status", "note"])
        prev_t = 0.0
        for i, (t, lvl) in enumerate(bounds):
            # silence length around the cut
            j = int(t / 0.010)
            a = j
            while a > 0 and db[a] < -35:
                a -= 1
            b = j
            while b < len(db) - 1 and db[b] < -35:
                b += 1
            sil = (b - a) * 0.010
            status = "PASS" if lvl < -30 else "CHECK"
            if str(i + 1) in pinned:
                status = "PINNED_BOUNDARY"
            w.writerow([i + 1, round(t, 3), round(lvl, 1), round(sil, 2), status,
                        pinned.get(str(i + 1), {}).get("reason", "")])
    print("wrote %d files" % len(entries))


if __name__ == "__main__":
    main()
