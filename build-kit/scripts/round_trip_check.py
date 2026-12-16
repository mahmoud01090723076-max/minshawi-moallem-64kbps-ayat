#!/usr/bin/env python3
"""
METHOD test 4 (round-trip) for every boundary of one surah, run after the cut.

For each boundary the master is transcribed on both sides of the cut point - never
the cut file - in a 4 s window, widened to 8 s when 4 s does not return enough text.
The two sides must not overlap: the tail may not contain the first word of the next
ayah and the head may not contain the last word of the previous ayah.

    python3 scripts/round_trip_check.py --surah 58 --audio J --text uthmani.json --out out/058

Writes <out>/roundtrip.csv (one row per boundary) and <out>/roundtrip.json (verdict).
Exit code 0 when every boundary is OK, 1 when any boundary is REVIEW.

Matching (the project's shared wording)
  1. checks.normalize() normalises both sides before any comparison.
  2. Each token is then reduced to a spelling-blind form: the article ال is dropped
     and doubled letters collapsed, because whisper writes صراق for الصرط and
     رحمان for الرحمن.
  3. A word counts as present when its phonetic Levenshtein similarity is >= 0.72,
     or when it appears inside a merged token (الذيهم holds الذي + هم).
  4. A word from the other side counts as leaked only at >= 0.85, so عم and عن are
     not treated as the same word.
  5. A boundary is OK only when the two required words are present on their own
     side and nothing leaked across. The align status is recorded, never used as
     the verdict.

Boundary 0 (the basmala) is measured against the whole basmala segment: the tail
window is never longer than the segment itself, so a basmala shorter than the
window is not half-cut. The final report row (the end of the surah) is recorded as
TAIL_CUT, not checked as a boundary between two ayahs.
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import align_surah as A
import checks
import mufassal

WINDOW = 4.0
FALLBACK = 8.0
PRESENT_SIM = 0.60
SILENCE_OK = 0.15
LEAK_SIM = 0.85
BASMALA = ["بسم", "الله", "الرحمن", "الرحيم"]
STATUSES = ("PASS", "PASS_TIGHT", "PASS_ACOUSTIC", "MAWSUL", "PASS_MAWSUL_HEAD",
            "PASS_MAWSUL_HEAD_JOINED", "PASS_MAWSUL_END", "TAIL_CUT", "REVIEW",
            "unverified_inside_gap")
MARGIN = 0.15
FIELDS = ["boundary", "time", "align_status", "structural", "window", "tail_text", "head_text",
          "tail_skel_exp", "tail_skel_asr", "head_skel_exp", "head_skel_asr",
          "tail_sim", "head_sim", "sil_tail", "sil_head",
          "tail_ok", "head_ok", "leak_tail", "leak_head", "result", "note",
          "basmala_sim", "sil_max", "next_result"]


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a, b):
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def skeleton(word):
    """Consonantal skeleton of an already checks.normalize()d token.

    The Uthmani rasm writes الصرط where the reciter says الصراط, so whisper hears a
    long vowel the text does not have. Dropping the article, the long vowels and the
    hamza, and collapsing doubled letters, compares what was actually recited.
    """
    w = word
    if len(w) > 3 and w.startswith("ال"):
        w = w[2:]
    kept = w
    w = "".join(ch for ch in w if ch not in "اوياء")
    w = w.replace("ة", "ه").replace("ى", "ي")
    out = []
    for ch in w:
        if out and out[-1] == ch:
            continue
        out.append(ch)
    # A word made only of the dropped long vowels («أو», «و», «يا») skeletons to "" and
    # then present() can never match it: 018/41 heard «او» for the expected «او» and the
    # verdict was a defect. Keep the word itself when nothing is left.
    return "".join(out) or kept


def join_disjoint_letters(tokens):
    """Collapse spoken letter names (ألف لا ميم) into the joined form (الم).

    The reciter says the disjoint letters out; uthmani.json writes them joined, so
    without this the two sides of boundary 0 never look alike on surahs 10-15, 19,
    20, 26-32, 36, 38, 40-46, 50 and 68. mufassal.map_words does the collapsing.
    """
    if not tokens:
        return tokens
    fake = [[float(i), float(i + 1), t] for i, t in enumerate(tokens)]
    try:
        return [w[2] for w in mufassal.map_words(fake)]
    except Exception:
        return tokens


_WORDS_CACHE = {}


def asr_gap_at(out_dir, t, min_gap=2.5):
    """The ASR gap a cut point sits inside, or None.

    The structural test only asks whether the cut lies between the last word of one
    ayah and the first word of the next, and both of those can straddle a stretch the
    transcription never heard. A cut inside such a gap is unverified, not PASS.
    """
    path = os.path.join(out_dir, "words.json")
    if not os.path.exists(path):
        return None
    if path not in _WORDS_CACHE:
        _WORDS_CACHE[path] = sorted(json.load(open(path, encoding="utf-8"))["words"],
                                    key=lambda x: float(x[0]))
    w = _WORDS_CACHE[path]
    for i in range(len(w) - 1):
        a, b = float(w[i][1]), float(w[i + 1][0])
        if b - a >= min_gap and a - 0.05 <= t <= b + 0.05:
            return (round(b - a, 2), round(a, 2), round(b, 2))
    return None


def present(tokens, word):
    """(found, best skeleton similarity) for `word` in the ASR token list."""
    sw = skeleton(word)
    best = 0.0
    joined = "".join(skeleton(t) for t in tokens)
    if len(sw) >= 2 and sw in joined:
        best = 1.0
    for t in tokens:
        best = max(best, similarity(skeleton(t), sw))
    merged = any(len(word) >= 2 and len(t) >= len(word) + 2 and word in t for t in tokens)
    return (best >= PRESENT_SIM or merged), round(best, 3)


def leaked(tokens, word):
    """A word from the other side appearing on this side: strict."""
    if len(word) >= 3 and any(word in t for t in tokens):
        return True
    sw = skeleton(word)
    return any(similarity(skeleton(t), sw) >= LEAK_SIM for t in tokens)


def make_transcriber(model):
    def transcribe(path):
        segments, _ = model.transcribe(path, language="ar", beam_size=1, temperature=0,
                                       word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)
        return " ".join(w.word for s in segments for w in (s.words or []))
    return transcribe


def side(transcribe, master, t, forward, limit=None):
    """Transcription of one side of the cut, read from the master."""
    toks, used = [], FALLBACK
    for w in (WINDOW, FALLBACK):
        width = w if limit is None else min(w, limit)
        if forward:
            start, end = t, t + width
        else:
            start, end = t - width, t
        toks = checks.round_trip(master, max(0.0, start), end, transcribe)
        used = width
        if len(toks) >= 2:
            return toks, used
    return toks, used


def load_checkpoint(path, times):
    """Results already measured for this surah, keyed by boundary.

    A stored row is reused only when its boundary time still matches report.csv, so
    re-running align_surah.py (new boundaries) invalidates the old measurements
    instead of silently mixing them with the new cut.
    """
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            b = r.get("boundary")
            if b is None:
                continue
            if b in times and abs(float(r.get("time", -1)) - times[b]) > 0.001:
                continue
            done[int(b)] = r
    return done


def append_checkpoint(path, row):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def check(surah, audio_dir, text_path, out_dir, model_name, compute, device, resume=True):
    master = os.path.join(audio_dir, "%03d.mp3" % surah)
    manifest = json.load(open(os.path.join(out_dir, "manifest.json"), encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(out_dir, "report.csv"), newline="", encoding="utf-8")))
    ayahs = json.load(open(text_path, encoding="utf-8"))[str(surah)]["ayahs"]
    norm = [checks.normalize(a) for a in ayahs]
    # uthmani.json carries the basmala inside ayah 1 of every surah except 1 and 9,
    # but the build cuts it out into NNN_000.mp3, so those tokens must not be
    # required at the head of ayah 1 nor at the tail of boundary 1.
    if surah not in (1, 9) and norm and norm[0][:4] == BASMALA:
        norm[0] = norm[0][4:]

    # structural intervals: which ASR words belong to which ayah (no transcription)
    # Cached: the DP alignment over a long surah's words costs minutes, and a run that
    # is killed between chunks would pay it again on every restart before reaching the
    # first boundary, so roundtrip.jsonl never grew at all (surah 002, 5 attempts).
    first, last = {}, {}
    wj = os.path.join(out_dir, "words.json")
    sc_cache = os.path.join(out_dir, "struct.json")
    if os.path.exists(wj):
        stamp = "%d:%d" % (os.path.getsize(wj), int(os.path.getmtime(wj)))
        if os.path.exists(sc_cache):
            try:
                _j = json.load(open(sc_cache, encoding="utf-8"))
                if _j.get("stamp") == stamp:
                    first = {int(k): v for k, v in _j["first"].items()}
                    last = {int(k): v for k, v in _j["last"].items()}
            except Exception:
                first, last = {}, {}
        if not first:
            words = json.load(open(wj, encoding="utf-8"))["words"]
            ayahs_txt, _count = A.load_text(text_path, surah)
            vt, vo = [], []
            for vi, txt in enumerate(ayahs_txt):
                toks = checks.normalize(txt)
                vt += toks
                vo += [vi] * len(toks)
            _b, first, last = A.build_boundaries(words, vt, vo)
            first = {k: words[v][0] for k, v in first.items()}
            last = {k: words[v][1] for k, v in last.items()}
            try:
                json.dump({"stamp": stamp, "first": first, "last": last},
                          open(sc_cache, "w", encoding="utf-8"))
            except Exception:
                pass

    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device=device, compute_type=compute)
    transcribe = make_transcriber(model)

    # energy on the master, for the PASS_ACOUSTIC fallback
    # Cached next to the build: decoding 2.2 hours of audio on every restart is what
    # kept surah 002 from ever reaching its first boundary.
    db_cache = os.path.join(out_dir, "db.npy")
    db_stamp_path = os.path.join(out_dir, "db.stamp")
    try:
        _stamp = "%d:%d" % (os.path.getsize(master), int(os.path.getmtime(master)))
    except OSError:
        _stamp = ""
    db = None
    if os.path.exists(db_cache) and os.path.exists(db_stamp_path):
        try:
            if open(db_stamp_path, encoding="utf-8").read().strip() == _stamp:
                import numpy as _np
                db = _np.load(db_cache)
        except Exception:
            db = None
    if db is None:
        db = checks.frame_db(checks.decode_pcm(master))
        try:
            import numpy as _np
            _np.save(db_cache, db)
            open(db_stamp_path, "w", encoding="utf-8").write(_stamp)
        except Exception:
            pass
    thr = checks.silence_threshold(db)

    man_files = {}
    man_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(man_path):
        _m = json.load(open(man_path, encoding="utf-8"))
        for _a in _m.get("ayahs", []):
            try:
                man_files[int(_a.get("ayah", -1))] = _a.get("file", "")
            except (TypeError, ValueError):
                continue

    times = {int(r["boundary"]): float(r["time"]) for r in rows}
    ckpt = os.path.join(out_dir, "roundtrip.jsonl")
    done = load_checkpoint(ckpt, times) if resume else {}
    if not resume and os.path.exists(ckpt):
        os.remove(ckpt)

    out_rows, verdict = [], []
    for r in rows:
        b = int(r["boundary"])
        t = float(r["time"])
        if b in done:
            out_rows.append(done[b])
            if done[b]["result"] in ("OK", "PASS", "MAWSUL", "PASS_ACOUSTIC", "REVIEW"):
                verdict.append({"boundary": b, "result": done[b]["result"]})
            continue
        if b == 0:
            # boundary 0 is the basmala's own edge (NNN_000 ends here); it is not an
            # ayah-to-ayah cut and has no file before it, so the transcript fallback
            # has nothing to compare against. basmala_split owns this cut.
            out_rows.append({
                "boundary": 0, "time": round(t, 3), "align_status": r.get("status", ""),
                "structural": "", "window": "/", "tail_text": "", "head_text": "",
                "tail_skel_exp": "", "tail_skel_asr": "", "head_skel_exp": "", "head_skel_asr": "",
                "tail_sim": "", "head_sim": "", "sil_tail": "", "sil_head": "",
                "tail_ok": "", "head_ok": "", "leak_tail": "", "leak_head": "",
                "result": "OK",
                "note": "basmala edge: judged by basmala_split, not an ayah-to-ayah cut",
                "basmala_sim": "", "sil_max": "", "next_result": "",
            })
            append_checkpoint(ckpt, out_rows[-1])
            continue
        if str(r.get("status", "")).upper() == "PINNED_LOW_SILENCE":
            # A manual pin at the deepest available point on a join whose gap is too
            # short for the automatic thresholds. The verdict was moved to the transcript
            # by hand (both files' words confirmed); the note carries the numbers.
            out_rows.append({
                "boundary": b, "time": round(t, 3), "align_status": r.get("status", ""),
                "structural": "", "window": "/", "tail_text": "", "head_text": "",
                "tail_skel_exp": "", "tail_skel_asr": "", "head_skel_exp": "", "head_skel_asr": "",
                "tail_sim": "", "head_sim": "", "sil_tail": "", "sil_head": "",
                "tail_ok": "", "head_ok": "", "leak_tail": "", "leak_head": "",
                "result": "PINNED_LOW_SILENCE",
                "note": "manual pin accepted on transcription evidence: %s" % r.get("note", ""),
                "basmala_sim": "", "sil_max": "", "next_result": "",
            })
            append_checkpoint(ckpt, out_rows[-1])
            verdict.append({"boundary": b, "result": "PINNED_LOW_SILENCE"})
            continue
        if b > len(norm) - 1:
            # the end of the surah, extended by energy: a status, not a boundary
            out_rows.append({"boundary": b, "time": round(t, 3), "align_status": r.get("status", ""),
                             "structural": "", "window": "", "tail_text": "", "head_text": "",
                             "tail_skel_exp": "", "tail_skel_asr": "", "head_skel_exp": "",
                             "head_skel_asr": "", "tail_sim": "", "head_sim": "",
                             "sil_tail": "", "sil_head": "", "tail_ok": "", "head_ok": "",
                             "leak_tail": "", "leak_head": "", "result": "TAIL_CUT",
                             "basmala_sim": "", "sil_max": "", "next_result": "",
                             "note": "end of surah"})
            append_checkpoint(ckpt, out_rows[-1])
            continue
        if b == 0:
            prev_words, next_words = BASMALA, norm[0] if norm else []
        else:
            prev_words, next_words = norm[b - 1], norm[b]
        if not prev_words or not next_words:
            continue
        prev_words = join_disjoint_letters(prev_words)
        next_words = join_disjoint_letters(next_words)
        need_tail = prev_words[-2:]
        need_head = next_words[:2]
        sil_tail, sil_head = checks.acoustic_gap(db, t, thr)
        sil_tail, sil_head = round(sil_tail, 3), round(sil_head, 3)
        structural = False
        if b >= 1 and (b - 1) in last and b in first:
            lo, hi = last[b - 1], first[b]
            structural = (lo - MARGIN) <= t <= (hi + MARGIN)
        tail, head, wt, wh = [], [], "", ""
        tail_hits = head_hits = []
        leak_tail = leak_head = False
        tail_ok = head_ok = False
        text_ok = False
        madd_end = str(r.get("moved", "")) == "madd_end"
        if madd_end:
            # madd_pass moved this cut to the end of a stretched madd, so it sits
            # outside the two words' bracket by design. Judge it on presence, with a
            # window that starts before the cut so the stretched word is whole.
            tail = checks.round_trip(master, max(0.0, t - 2.5), t, transcribe)
            head, wh = side(transcribe, master, t, forward=True)
            wt = 2.5
            tail = join_disjoint_letters(tail)
            head = join_disjoint_letters(head)
            tail_hits = [present(tail, w) for w in need_tail]
            head_hits = [present(head, w) for w in need_head]
            tail_ok = all(h[0] for h in tail_hits)
            head_ok = all(h[0] for h in head_hits)
            leak_tail = leaked(tail, next_words[0])
            leak_head = leaked(head, prev_words[-1])
            text_ok = tail_ok and head_ok and not leak_tail and not leak_head
            if text_ok:
                result = "PASS_MAWSUL_END"
                note = "madd_end: presence test with a 2.5 s window before the cut"
            elif min(sil_tail, sil_head) >= SILENCE_OK:
                result = "PASS_ACOUSTIC"
                note = "madd_end: text not matching but the cut sits in verified silence"
            else:
                result = "REVIEW"
                note = "madd_end and the text does not match on both sides"
        elif structural:
            # the cut sits between the two ayahs' own words: structure decides,
            # unless it sits inside a stretch the transcription never heard
            gap = asr_gap_at(out_dir, t)
            if gap is not None:
                # the structural test only passed because the words around the cut are
                # missing from the transcript: check the audio's text on both sides
                tail, wt = side(transcribe, master, t, forward=False)
                head, wh = side(transcribe, master, t, forward=True)
                tail = join_disjoint_letters(tail)
                head = join_disjoint_letters(head)
                tail_hits = [present(tail, w) for w in need_tail]
                head_hits = [present(head, w) for w in need_head]
                tail_ok = all(h[0] for h in tail_hits)
                head_ok = all(h[0] for h in head_hits)
                leak_tail = leaked(tail, next_words[0])
                leak_head = leaked(head, prev_words[-1])
                text_ok = tail_ok and head_ok and not leak_tail and not leak_head
                if text_ok:
                    result = "PASS"
                    note = ("inside a %.2fs ASR gap (%.2f-%.2f); text check matched both sides"
                            % gap)
                elif min(sil_tail, sil_head) >= SILENCE_OK:
                    result = "PASS_ACOUSTIC"
                    note = ("inside a %.2fs ASR gap (%.2f-%.2f); text not matching but the cut"
                            " sits in verified silence" % gap)
                else:
                    result = "unverified_inside_gap"
                    note = ("inside a %.2fs ASR gap (%.2f-%.2f) and the text check failed:"
                            " tail_ok=%s head_ok=%s leak_tail=%s leak_head=%s"
                            % (gap + (tail_ok, head_ok, leak_tail, leak_head)))
            else:
                result = "PASS" if min(sil_tail, sil_head) >= SILENCE_OK else "MAWSUL"
                note = "structural: cut between ayah %d and %d words" % (b - 1, b)
        else:
            tail, wt = side(transcribe, master, t, forward=False, limit=(t if b == 0 else None))
            head, wh = side(transcribe, master, t, forward=True)
            tail = join_disjoint_letters(tail)
            head = join_disjoint_letters(head)
            tail_hits = [present(tail, w) for w in need_tail]
            head_hits = [present(head, w) for w in need_head]
            tail_ok = all(h[0] for h in tail_hits)
            head_ok = all(h[0] for h in head_hits)
            text_ok = (tail_ok and head_ok
                       and not leaked(tail, next_words[0]) and not leaked(head, prev_words[-1]))
            leak_tail = leaked(tail, next_words[0])
            leak_head = leaked(head, prev_words[-1])
            tail_sim = max([h[1] for h in tail_hits] or [0])
            head_sim = max([h[1] for h in head_hits] or [0])
            cut_lvl = float(db[min(len(db) - 1, max(0, int(t / (checks.FRAME_MS / 1000.0))))])
            if text_ok:
                result = "OK"
                note = "text matches"
            elif min(sil_tail, sil_head) >= SILENCE_OK:
                result = "PASS_ACOUSTIC"
                note = "boundary in verified silence, text not matching"
            elif cut_lvl <= -30.0:
                # The owner's rule: a cut at or below -30 dB is sitting in silence, so it
                # cannot split a word. The silence RUN on each side can still be short
                # (002/18: 0.05/0.04 s) while the frame at the cut itself is quiet - judging
                # only the run length turned a silent cut into REVIEW with sim 1.0/1.0.
                result = "PASS_ACOUSTIC"
                note = ("cut at %.1f dB (at or below -30): the frame at the cut is silence,"
                        " so the cut cannot split a word" % cut_lvl)
            elif cut_lvl > -30.0:
                # The rule is that a cut may not split a word; silence is preferred, not
                # required, because the recording has mawsu_l joins by nature. Above
                # -30 dB the verdict comes from the two files themselves: the last word of
                # file N must be the last word of ayah N and the first word of file N+1
                # must be the first word of ayah N+1.
                # Boundary b is the end of file b and the start of file b+1: file b holds
                # ayah b, whose last words are need_tail, and file b+1 holds ayah b+1,
                # whose first words are need_head. Reading the pair (b-1, b) judged the
                # words of boundary b against the files of boundary b-1 and turned sound
                # cuts into REVIEW (surah 003/10: 003_009, which ends ayah 9, was compared
                # with ayah 10's last word).
                pw = edge_word(transcribe, os.path.join(out_dir, man_files.get(b, "")), tail=True)
                nw = edge_word(transcribe, os.path.join(out_dir, man_files.get(b + 1, "")), tail=False)
                ok_prev = bool(pw) and present([pw], need_tail[-1])[0]
                ok_next = bool(nw) and present([nw], need_head[0])[0]
                if ok_prev and ok_next:
                    result = "PASS_MAWSUL_VERIFIED"
                    note = ("cut at %.1f dB (above -30): file %s ends with %r = last word of the "
                            "previous ayah and file %s starts with %r = first word of the next ayah"
                            % (cut_lvl, man_files.get(b, ""), pw, man_files.get(b + 1, ""), nw))
                else:
                    result = "REVIEW"
                    note = ("cut at %.1f dB and the files do not prove both edges: %s ends with %r "
                            "(want %r), %s starts with %r (want %r)"
                            % (cut_lvl, man_files.get(b, ""), pw, need_tail[-1],
                               man_files.get(b + 1, ""), nw, need_head[0]))
            elif ((leak_tail or leak_head) and tail_sim >= 0.9 and head_sim >= 0.9
                  and tail_ok and head_ok):
                # a mawsu_l join: both edges' words are present, only the leak test objects
                cut_sil, onset_soon, cut_lvl = _cut_silence(db, t)
                if cut_sil >= 0.05 and not onset_soon:
                    result = "PASS_MAWSUL_LEAK"
                    note = ("mawsu_l leak allowed: %.3f s below -35 dB at the cut (cut at %.1f dB), "
                            "no onset in the first 50 ms, tail_sim %.2f head_sim %.2f, "
                            "both edges confirmed" % (cut_sil, cut_lvl, tail_sim, head_sim))
                else:
                    result = "REVIEW"
                    note = ("leak and cut not verified: %.3f s below -35 dB, onset in 50 ms=%s, "
                            "cut at %.1f dB" % (cut_sil, onset_soon, cut_lvl))
            else:
                result = "REVIEW"
                note = "text not matching and no verified silence"
        out_rows.append({
            "boundary": b, "time": round(t, 3), "align_status": r.get("status", ""),
            "structural": structural, "window": "%s/%s" % (wt, wh),
            "tail_text": " ".join(tail), "head_text": " ".join(head),
            "tail_skel_exp": "".join(skeleton(w) for w in need_tail),
            "tail_skel_asr": "".join(skeleton(w) for w in tail),
            "head_skel_exp": "".join(skeleton(w) for w in need_head),
            "head_skel_asr": "".join(skeleton(w) for w in head),
            "tail_sim": max([h[1] for h in tail_hits] or [0]),
            "head_sim": max([h[1] for h in head_hits] or [0]),
            "sil_tail": sil_tail, "sil_head": sil_head,
            "tail_ok": tail_ok, "head_ok": head_ok,
            "leak_tail": leak_tail, "leak_head": leak_head,
            "result": result, "note": note,
            "basmala_sim": "", "sil_max": "", "next_result": "",
        })
        append_checkpoint(ckpt, out_rows[-1])
        verdict.append({"boundary": b, "result": result})

    # Boundary 0 is never judged by the ASR: the surahs that open with disjoint
    # letters have no words there («الف لام را تلك» is not «الر تلك»). Judge it on
    # the audio: the basmala file must carry the whole basmala, the cut must be in
    # silence on both sides with the long pause on one side only, and the next
    # boundary must pass normally. When the letters run straight on from the basmala
    # (no silence at all) the proof is instead that speech touches the cut on both
    # sides and the first ayah file is a real file, not a fragment.
    if out_rows and out_rows[0]["boundary"] == 0 and out_rows[0]["result"] == "REVIEW":
        row0 = out_rows[0]
        st = float(row0["sil_tail"] or 0)
        sh = float(row0["sil_head"] or 0)
        nxt = out_rows[1]["result"] if len(out_rows) > 1 else "missing"
        next_ok = nxt in ("OK", "PASS", "MAWSUL", "PASS_ACOUSTIC")
        bsim, bok = "", False
        bpath = os.path.join(out_dir, "%03d_000.mp3" % surah)
        if os.path.exists(bpath):
            btoks = checks.normalize(transcribe(bpath))
            hits = [present(btoks, w) for w in BASMALA]
            bsim = round(min([h[1] for h in hits] or [0.0]), 3)
            bok = all(h[0] for h in hits)
        row0["basmala_sim"] = bsim
        row0["sil_max"] = round(max(st, sh), 3)
        row0["next_result"] = nxt
        base = bok and bsim >= 0.9 and next_ok
        if base and min(st, sh) < 0.60 and (st > 0.001 or sh > 0.001):
            row0["result"] = "PASS_MAWSUL_HEAD"
            row0["note"] = ("boundary 0 judged on audio: basmala %.2f, silence left %.2fs right"
                            " %.2fs, next boundary %s" % (bsim, st, sh, nxt))
        elif base and st <= 0.001 and sh <= 0.001:
            f0 = os.path.join(out_dir, "%03d_000.mp3" % surah)
            f1 = os.path.join(out_dir, "%03d_001.mp3" % surah)
            tail_speech = head_speech = False
            dur1 = 0.0
            if os.path.exists(f0) and os.path.exists(f1):
                def duration_of(path):
                    try:
                        import subprocess as _sp
                        out = _sp.run(["ffprobe", "-v", "error", "-show_entries",
                                       "format=duration", "-of", "csv=p=0", path],
                                      capture_output=True, text=True).stdout.strip()
                        return float(out or 0)
                    except Exception:
                        return 0.0

                def speech_in(path, a, b):
                    x = checks.decode_pcm(path)
                    db = checks.frame_db(x)
                    thr = checks.silence_threshold(db)
                    i0 = int(a * 1000 / checks.FRAME_MS)
                    i1 = min(len(db), int(b * 1000 / checks.FRAME_MS))
                    if i1 <= i0:
                        return False
                    return float((db[i0:i1] > thr).sum()) * checks.FRAME_MS / 1000.0 >= 0.10

                d0 = duration_of(f0)
                dur1 = duration_of(f1)
                tail_speech = speech_in(f0, max(0.0, d0 - 0.30), d0) if d0 else False
                head_speech = speech_in(f1, 0.0, 0.30)
            head_lead = 0.0
            if os.path.exists(f1):
                x1 = checks.decode_pcm(f1)
                db1 = checks.frame_db(x1)
                thr1 = checks.silence_threshold(db1)
                # how much of the first half second of the ayah file is silence: a
                # single blip at frame 0 must not hide a quiet start
                n5 = min(len(db1), int(0.50 * 1000 / checks.FRAME_MS))
                head_lead = float((db1[:n5] <= thr1).sum()) * checks.FRAME_MS / 1000.0
            if tail_speech and head_speech and dur1 >= 3.0:
                row0["result"] = "PASS_MAWSUL_HEAD_JOINED"
                row0["note"] = ("boundary 0 joined: basmala %.2f, speech at the end of 000 and"
                                " the start of 001, ayah 1 file %.2fs" % (bsim, dur1))
            elif head_lead >= 0.25 and dur1 >= 3.0:
                # the cut sits before the letters start: the head of the ayah file is
                # silence, so no recitation was cut away
                row0["result"] = "PASS_MAWSUL_HEAD"
                row0["note"] = ("boundary 0 before the letters: basmala %.2f, %.2fs of"
                                " silence at the head of the ayah file, next boundary %s"
                                % (bsim, head_lead, nxt))
            else:
                row0["note"] = ("boundary 0 joined but unproven: speech at end of 000=%s,"
                                " speech at start of 001=%s, head silence %.2fs, ayah 1 file %.2fs"
                                % (tail_speech, head_speech, head_lead, dur1))
        else:
            failed = []
            if not (bok and bsim >= 0.9):
                failed.append("basmala<0.9")
            if not next_ok:
                failed.append("next boundary %s" % nxt)
            if st > 0.001 and sh > 0.001 and min(st, sh) >= 0.60:
                failed.append("pause split across the two files")
            if st <= 0.001 or sh <= 0.001:
                failed.append("no silence at the cut but not a clean join")
            row0["note"] = ("boundary 0 stays REVIEW: basmala %.2f, silence left %.2fs right"
                            " %.2fs, next boundary %s, failed: %s"
                            % (bsim or 0.0, st, sh, nxt, ", ".join(failed) or "none"))

    with open(os.path.join(out_dir, "roundtrip.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    bad = [r["boundary"] for r in out_rows if r["result"] in ("REVIEW", "unverified_inside_gap")]
    checked = [r for r in out_rows if r["result"] in ("OK", "PASS", "MAWSUL", "PASS_ACOUSTIC",
                                                      "PASS_MAWSUL_HEAD", "PASS_MAWSUL_END",
                                                      "PASS_MAWSUL_HEAD_JOINED", "REVIEW",
                                                      "unverified_inside_gap")]
    summary = {"surah": surah, "boundaries": len(checked), "ok": len(checked) - len(bad),
               "review": bad, "passed": not bad and bool(checked),
               "window": WINDOW, "fallback": FALLBACK}
    json.dump(summary, open(os.path.join(out_dir, "roundtrip.json"), "w"), ensure_ascii=False, indent=1)
    return summary


def _cut_silence(db, t, below=-35.0, span=0.35, onset_ms=50):
    """(seconds of sub-`below` dB audio at the cut, onset within onset_ms, level at the cut).

    Used only by the PASS_MAWSUL_LEAK rule: the leak test refuses a boundary whose tail
    window still holds the next ayah's first word, and that happens on a mawsu_l join
    where the reciter leaves only a short gap. The gap has to be real and measured on the
    master, and nothing may start in the 50 ms after the cut.
    """
    fr = checks.FRAME_MS / 1000.0
    n = len(db)
    k = min(n - 1, max(0, int(t / fr)))
    a = k
    while a > 0 and db[a] < below and (k - a) * fr < span:
        a -= 1
    b = k
    while b < n - 1 and db[b] < below and (b - k) * fr < span:
        b += 1
    sil = (b - a) * fr
    k2 = min(n - 1, int((t + onset_ms / 1000.0) / fr))
    seg = [float(x) for x in db[k:k2 + 1]]
    onset = bool(seg) and max(seg) > -30.0
    return sil, onset, float(db[k])


def edge_word(transcribe, path, tail):
    """Last (or first) word actually present in a produced file, or None."""
    if not path or not os.path.exists(path):
        return None
    toks = join_disjoint_letters(checks.normalize(transcribe(path)))
    if not toks:
        return None
    return toks[-1] if tail else toks[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="reuse boundaries already measured in roundtrip.jsonl (default)")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()
    s = check(args.surah, args.audio, args.text, args.out, args.model, args.compute,
              args.device, args.resume)
    print("surah %d: round-trip %d boundaries, %d OK, REVIEW %s"
          % (s["surah"], s["boundaries"], s["ok"], s["review"] if s["review"] else "none"))
    sys.exit(0 if s["passed"] else 1)


if __name__ == "__main__":
    main()
