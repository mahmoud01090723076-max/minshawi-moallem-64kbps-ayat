#!/usr/bin/env python3
"""
Move every boundary that lands inside a word to the end of that word.

checks.check_boundary only reports REVIEW when it finds no usable point at all, and
it tolerates a cut inside a long word when the cut is close to one of its edges
(the "inside_word_near_edge" case). On a stretched madd that tolerance lets a cut
sit in the middle of the sound: on surah 41 the first file came out 0.25 s long
with the rest of «حم» in the next file.

This pass looks at every boundary, not only the REVIEW ones. For each it
transcribes a window around the cut from the master and, if the cut falls inside a
word while the audio there is not silent, it moves the cut to the end of that word
plus 0.06 s, re-cuts the two files either side, and records the boundary as MAWSUL
with the reason.

    python3 scripts/madd_pass.py --surah 41 --audio J --text uthmani.json --out out/041
    python3 scripts/madd_pass.py --surah 41 ... --dry-run

Speed: the whisper model is loaded once for the whole surah (a fresh model per
boundary cost 8 s each and two live models is what used to OOM the box), and every
boundary's verdict is appended to <out>/madd.jsonl as soon as it is decided, so a
run that is interrupted resumes where it stopped instead of starting over.

Run it after align_surah.py and basmala_split.py, before round_trip_check.
"""

import argparse
import csv
import difflib
import gc
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import align_surah as A
import checks

EDGE_PAD = 0.06
RADIUS = 8.0
FIELDS = ["boundary", "time", "level", "threshold", "word", "side", "decision"]


def similar(a, b):
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def walk_end(spans, t, right_first, max_gap=1.5, max_extra=12.0):
    """End of the last word after `t` that still belongs to the previous ayah.

    whisper writes a stretched madd as several tokens («يس» -> يا + سيم, «والطور» ->
    وقور), and the cut belongs after the last of them. Walk forward until a token
    matches the next ayah's first word.
    """
    end_t = None
    for s2, e2, tk2 in sorted(spans):
        if e2 <= t + 0.02:
            continue
        if right_first and any(similar(x, right_first) for x in tk2):
            break
        if end_t is not None and s2 - end_t > max_gap:
            break
        if e2 - t > max_extra:
            break
        end_t = e2
    return end_t


def _prev_next(spans, t):
    """(end of the last word before t, start of the first word after t) in the window."""
    ends = [e for s, e, tk in spans if e <= t + 0.02]
    starts = [s for s, e, tk in spans if s >= t - 0.02]
    if not ends or not starts:
        return None
    return max(ends), min(starts)


def _starts_between(spans, t, new_t, margin=0.03):
    """True when a word begins between the old cut and the new one.

    walk_end stops only on a token that resembles the next ayah's first word; when the
    ASR splits that word («وطور» -> «و» + «طور») the walk runs past it and the cut lands
    inside the next ayah: 095/1 went to 9.040, inside «سينين», and 091/2 to 11.44,
    inside «والنهار». A word onset between the two points means the move would swallow
    its beginning, so the cut stays where it was.
    """
    lo, hi = min(t, new_t) - margin, max(t, new_t)
    return any(lo <= s <= hi for s, e, tk in spans)


def _inside_span(spans, t, margin=0.03):
    """True when the cut would land inside a word (not merely cross its onset).

    _starts_between only sees a word that BEGINS between the old and the new cut. When
    the ASR's own onset is late the cut can already be past it, and the hole branch
    then walks to the last speech frame of what is really the next ayah's first word:
    019/95 sat at 1210.325 inside «الذين». A cut strictly inside any span is refused.
    """
    return any(s + margin <= t < e for s, e, tk in spans)


def pcm(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                          "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4")


def cut_file(src, out_path, start, end, bitrate):
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}",
                    "-t", f"{end - start:.3f}", "-i", src, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", bitrate, out_path], check=True)
    return float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", out_path],
                                capture_output=True, text=True).stdout.strip() or 0)


def load_model(args):
    from faster_whisper import WhisperModel
    return WhisperModel(args.model, device=args.device, compute_type=args.compute)


def transcribe_with(model, path):
    """The transcription align_surah.transcribe makes, with a model we already hold."""
    segments, _ = model.transcribe(
        path,
        language="ar",
        beam_size=1,
        temperature=0,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append([float(w.start), float(w.end), w.word])
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=A.DEFAULT_MODEL)
    ap.add_argument("--compute", default=A.DEFAULT_COMPUTE)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bitrate", default="64k")
    ap.add_argument("--radius", type=float, default=RADIUS)
    ap.add_argument("--fragment-max", type=float, default=1.0,
                    help="a file before the cut shorter than this is a fragment and the cut moves")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--needs-only", action="store_true",
                    help="only boundaries that look tight: MAWSUL, from_word_end < 0.15, "
                         "or tail/head silence < 0.15 (skips everything else without transcribing)")
    ap.add_argument("--boundaries", default=None, help="explicit list, e.g. 3,17,42")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    man_path = os.path.join(args.out, "manifest.json")
    rep_path = os.path.join(args.out, "report.csv")
    for p in (src, man_path, rep_path):
        if not os.path.exists(p):
            sys.exit("missing: %s" % p)
    manifest = json.load(open(man_path, encoding="utf-8"))
    ay = manifest["ayahs"]
    rows = list(csv.DictReader(open(rep_path, newline="", encoding="utf-8")))
    # Pinned boundaries are hand-chosen in pinned_boundaries.json; this pass must not
    # move them, or the pin would not survive a re-run.
    pins = set()
    pin_path = os.path.join(args.out, "pinned_boundaries.json")
    if os.path.exists(pin_path):
        pins = {int(k) for k in json.load(open(pin_path, encoding="utf-8"))}
    offset = 1 if int(ay[0].get("ayah", 1)) == 0 else 0
    texts, _ = A.load_text(args.text, args.surah)
    texts = [checks.normalize(t) for t in texts]

    def text_of(i):
        if offset and i == 0:
            return texts[0][:4]
        return texts[ay[i]["ayah"] - 1]

    # resume: one line per boundary already decided
    jl_path = os.path.join(args.out, "madd.jsonl")
    done = {}
    if os.path.exists(jl_path):
        for line in open(jl_path, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            done[str(d["boundary"])] = d

    # A run killed mid-pass (the driver gives this step a time budget) can leave the
    # files re-cut while manifest.json still holds the old edges: the pass writes the
    # manifest once at the end, and the next run skips the already-decided boundary.
    # Reconcile from madd.jsonl before deciding anything new. Surah 078 boundaries
    # 7/19/24/25 were cut at the new time but recorded at the old one this way.
    repaired = 0
    for key, d in done.items():
        if d.get("decision") not in ("moved", "moved_after_gap", "snap"):
            continue
        try:
            k = int(key)
            new_t = round(float(d.get("time")), 3)
        except (TypeError, ValueError):
            continue
        if (offset and k == 0) or k in pins:
            # boundary 0 belongs to basmala_split; a hand-chosen boundary is immune: madd.jsonl may hold an older decision
            # from before the pin was written, and re-cutting from it would silently
            # undo the pin on every re-run
            continue
        if k not in range(1, len(ay)):
            continue
        left, right = k - 1 + offset, k + offset
        if not (0 <= left < len(ay) and 0 <= right < len(ay)):
            continue
        if abs(float(ay[left]["end"]) - new_t) < 0.005 and abs(float(ay[right]["start"]) - new_t) < 0.005:
            continue
        if not (ay[left]["start"] + 0.02) < new_t < (ay[right]["end"] - 0.02):
            continue
        d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                      ay[left]["start"], new_t, args.bitrate)
        d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                      new_t, ay[right]["end"], args.bitrate)
        ay[left].update(end=new_t, duration=round(d1, 3))
        ay[right].update(start=new_t, duration=round(d2, 3))
        for r in rows:
            if str(r.get("boundary")) == str(k):
                r["time"] = new_t
                break
        repaired += 1
    if repaired:
        print("surah %d: repaired %d boundary(ies) left out of step by an earlier killed run"
              % (args.surah, repaired), flush=True)

    def wanted(r):
        if not str(r.get("boundary", "")).isdigit():
            return False
        if int(r["boundary"]) in pins:
            return False
        if args.boundaries:
            return str(r["boundary"]) in [b.strip() for b in args.boundaries.split(",")]
        if not args.needs_only:
            return True
        if str(r.get("status", "")).upper() == "MAWSUL":
            return True
        for key in ("from_word_end", "tail", "head"):
            try:
                if abs(float(r.get(key))) < 0.15:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    todo = [r for r in rows if wanted(r) and str(r["boundary"]) not in done]
    print("surah %d: %d boundaries, %d selected, %d already decided, %d to check, %d pinned"
          % (args.surah, len([r for r in rows if str(r.get("boundary", "")).isdigit()]),
             len([r for r in rows if wanted(r)]), len(done), len(todo), len(pins)), flush=True)

    model = None
    log = []
    moved = 0
    jl = open(jl_path, "a", encoding="utf-8")
    try:
        for r in todo:
            k = int(r["boundary"])
            if offset and k == 0:
                # boundary 0 is the basmala's own edge, set by basmala_split: moving it
                # here only produces a SNAP_NONE on a cut that was already in silence
                continue
            if k in pins:
                # hand-chosen: never judged, never moved, never re-cut here
                continue
            left, right = k - 1 + offset, k + offset
            if left < 0 or right >= len(ay):
                continue
            t = float(r["time"])
            w0 = max(0.0, t - args.radius)
            wav = "/tmp/_mp_%03d.wav" % args.surah
            subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{w0:.3f}",
                            "-t", f"{2 * args.radius:.3f}", "-i", src, "-ac", "1",
                            "-ar", "16000", wav], check=True)
            if model is None:
                model = load_model(args)
            words = transcribe_with(model, wav)
            spans = checks.word_spans(words, offset=w0)

            # energy at the cut, threshold over the whole window
            x = pcm(src, w0, 2 * args.radius)
            ldb = checks.frame_db(x)
            lthr = checks.silence_threshold(ldb)
            kc = min(len(ldb) - 1, max(0, int((t - w0) * 1000 / checks.FRAME_MS)))
            level = round(float(ldb[kc]), 1)

            rec = {"boundary": k, "time": t, "level": level, "threshold": round(lthr, 1),
                   "word": "", "side": "", "decision": "left_alone"}
            idx = checks.inside_word(spans, t)
            if idx is None:
                # The cut sits in a hole the transcription left. When that hole holds
                # real speech, the speech is the rest of the previous ayah (a stretched
                # madd the ASR never wrote down) and the cut belongs after it. Surah 36
                # boundary 1 sat at 5.17 with "يس" running on to ~7.6, so 036_001 came
                # out 0.09 s and 036_002 swallowed ayahs 1 and 2.
                rec["decision"] = "not_inside_word"
                if float(ay[left].get("duration", 99)) < args.fragment_max:
                    right_first0 = (text_of(right) or [""])[0]
                    end_t = walk_end(spans, t, right_first0)
                    new_t = round(end_t + EDGE_PAD, 3) if end_t else None
                    if new_t and (ay[left]["start"] + 0.02) < new_t < (ay[right]["end"] - 0.02) \
                            and not _starts_between(spans, t, new_t) \
                            and not _inside_span(spans, new_t):
                        rec.update(decision="moved_after_gap", side="after", old_time=t, time=round(new_t, 3))
                        print("  boundary %d %.3f -> %.3f (walk to the end of the madd)"
                              % (k, t, new_t), flush=True)
                        if not args.dry_run:
                            d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                                          ay[left]["start"], new_t, args.bitrate)
                            d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                                          new_t, ay[right]["end"], args.bitrate)
                            ay[left].update(end=round(new_t, 3), duration=round(d1, 3))
                            ay[right].update(start=round(new_t, 3), duration=round(d2, 3))
                            r.update(time=new_t, status="PASS_ACOUSTIC", moved="madd_end",
                                     note=(r.get("note", "") + " | the file before the cut was a"
                                           " fragment; cut moved to the end of the madd"
                                           ).strip(" |"))
                        moved += 1
                        jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jl.flush()
                        log.append(rec)
                        continue
                pw = _prev_next(spans, t)
                if pw is not None:
                    prev_end, next_start = pw
                    hole = next_start - prev_end
                    if 1.0 <= hole <= 12.0:
                        x2 = pcm(src, prev_end, hole + 0.02)
                        db2 = checks.frame_db(x2)
                        thr2 = checks.silence_threshold(db2)
                        sp = db2 > thr2
                        if sp.any():
                            last = int(len(sp) - sp[::-1].argmax())
                            new_t = round(prev_end + last * checks.FRAME_MS / 1000.0 + EDGE_PAD, 3)
                            if (ay[left]["start"] + 0.02) < new_t < (ay[right]["end"] - 0.02) \
                                    and not _starts_between(spans, t, new_t) \
                            and not _inside_span(spans, new_t):
                                rec.update(decision="moved_after_gap", side="after", old_time=t, time=round(new_t, 3))
                                print("  boundary %d %.3f -> %.3f (after a %.2fs ASR hole)"
                                      % (k, t, new_t, hole), flush=True)
                                if not args.dry_run:
                                    d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                                                  ay[left]["start"], new_t, args.bitrate)
                                    d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                                                  new_t, ay[right]["end"], args.bitrate)
                                    ay[left].update(end=round(new_t, 3), duration=round(d1, 3))
                                    ay[right].update(start=round(new_t, 3), duration=round(d2, 3))
                                    r.update(time=new_t, status="PASS_ACOUSTIC",
                                             moved="madd_end",
                                             note=(r.get("note", "") + " | asr hole of %.2fs"
                                                   " after the cut holds the rest of the ayah;"
                                                   " cut moved after it" % hole).strip(" |"))
                                moved += 1
            elif level < lthr:
                s, e, toks = spans[idx]
                rec["word"] = " ".join(toks)
                rec["decision"] = "silent_frame"
                # a quiet frame inside the word is not proof the cut is right: when the
                # file before it is a fragment, the madd runs on and the cut moves to
                # the end of the word (036_001 was 0.09 s of «يس»)
                if float(ay[left].get("duration", 99)) < args.fragment_max:
                    right_first0 = (text_of(right) or [""])[0]
                    end_t = walk_end(spans, t, right_first0)
                    new_t = round(end_t + EDGE_PAD, 3) if end_t else None
                    if (ay[left]["start"] + 0.02) < new_t < (ay[right]["end"] - 0.02) \
                            and not _starts_between(spans, t, new_t) \
                            and not _inside_span(spans, new_t):
                        rec.update(decision="moved_after_gap", side="after", old_time=t, time=round(new_t, 3))
                        print("  boundary %d %.3f -> %.3f (after a fragment file)"
                              % (k, t, new_t), flush=True)
                        if not args.dry_run:
                            d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                                          ay[left]["start"], new_t, args.bitrate)
                            d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                                          new_t, ay[right]["end"], args.bitrate)
                            ay[left].update(end=round(new_t, 3), duration=round(d1, 3))
                            ay[right].update(start=round(new_t, 3), duration=round(d2, 3))
                            r.update(time=new_t, status="PASS_ACOUSTIC", moved="madd_end",
                                     note=(r.get("note", "") + " | the file before the cut was"
                                           " a fragment; cut moved to the end of the madd"
                                           ).strip(" |"))
                        moved += 1
            else:
                s, e, toks = spans[idx]
                rec["word"] = " ".join(toks)
                left_t, right_t = text_of(left), text_of(right)
                left_last = left_t[-1] if left_t else ""
                right_first = right_t[0] if right_t else ""
                tiny_left = float(ay[left].get("duration", 99)) < args.fragment_max
                belongs_right = any(similar(tk, right_first) for tk in toks)
                belongs_left = any(similar(tk, left_last) for tk in toks)
                if tiny_left:
                    # the file before the cut is a fragment (036_001 was 0.09 s for
                    # «يس»): the stretched madd carries on past the cut, so the cut
                    # belongs after the word it is inside
                    new_t, side = round(e + EDGE_PAD, 3), "after"
                elif belongs_right and not belongs_left:
                    new_t, side = round(max(0.0, s - EDGE_PAD), 3), "before"
                elif belongs_left and not belongs_right:
                    new_t, side = round(e + EDGE_PAD, 3), "after"
                else:
                    new_t, side = None, "unknown"
                if new_t is None:
                    rec["decision"] = "owner_unknown"
                elif new_t >= ay[right]["end"] - 0.02 or new_t <= ay[left]["start"] + 0.02:
                    rec["decision"] = "no_room"
                else:
                    rec.update(side=side, decision="moved", old_time=t, time=round(new_t, 3))
                    print("  boundary %d %.3f -> %.3f (%s %r)" % (k, t, new_t, side, " ".join(toks)),
                          flush=True)
                    if not args.dry_run:
                        d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                                      ay[left]["start"], new_t, args.bitrate)
                        d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                                      new_t, ay[right]["end"], args.bitrate)
                        ay[left].update(end=round(new_t, 3), duration=round(d1, 3))
                        ay[right].update(start=round(new_t, 3), duration=round(d2, 3))
                        r.update(time=new_t, status="MAWSUL", moved="madd_end",
                                 note=(r.get("note", "") + " | mawsu_l: cut was inside %r, "
                                       "moved %s it" % (" ".join(toks), side)).strip(" |"))
                    moved += 1
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            log.append(rec)
    finally:
        jl.close()
        del model
        gc.collect()


    # A moved cut can land where the audio is still loud (the madd's own decay): 078/26
    # was moved to a -9.8 dB frame, 091/2 to 0.6 s inside the next word. Snap every moved
    # boundary to the deepest point of the energy curve within +-SNAP_WINDOW, and mark
    # SNAP_NONE when nothing there is at least SNAP_GAIN dB quieter so the round-trip can
    # refuse it instead of shipping a cut that sits inside speech.
    SNAP_WINDOW, SNAP_GAIN = 0.35, 6.0
    snapped = 0
    snap_targets = []
    for r in rows:
        if not str(r.get("boundary", "")).isdigit():
            continue
        if str(r.get("moved", "")) != "madd_end":
            continue
        snap_targets.append((int(r["boundary"]), round(float(r["time"]), 3)))
    for k, t0 in sorted(snap_targets):
        if (offset and k == 0) or k in pins:
            continue
        left, right = k - 1 + offset, k + offset
        if not (0 <= left < len(ay) and 0 <= right < len(ay)):
            continue
        if abs(float(ay[left]["end"]) - t0) > 0.005:
            continue
        xs = pcm(src, max(0.0, t0 - SNAP_WINDOW), 2 * SNAP_WINDOW)
        dbs = checks.frame_db(xs)
        if not len(dbs):
            continue
        fr = checks.FRAME_MS / 1000.0
        kc = min(len(dbs) - 1, int(SNAP_WINDOW / fr))
        cur = float(dbs[kc])
        # keep off the window edges: the decoder returns a partial frame there and its
        # -99 dB silence is not a real quiet point in the recitation
        lo_i, hi_i = 2, len(dbs) - 3
        if hi_i <= lo_i:
            continue
        cand = [i for i in range(lo_i, hi_i + 1) if dbs[i] > -70.0]
        if not cand:
            continue
        j = min(cand, key=lambda i: dbs[i])
        best = round(max(0.0, t0 - SNAP_WINDOW) + j * fr, 3)
        gain = cur - float(dbs[j])
        row = None
        for r in rows:
            if str(r.get("boundary")) == str(k):
                row = r
                break
        if gain < SNAP_GAIN or abs(best - t0) < 0.005 or not (ay[left]["start"] + 0.02) < best < (ay[right]["end"] - 0.02):
            if row is not None:
                row["status"] = "SNAP_NONE"
                row["note"] = (str(row.get("note", "")) + " | SNAP_NONE: nothing %.0f dB quieter within %.2f s, cut sits at %.1f dB"
                               % (SNAP_GAIN, SNAP_WINDOW, cur)).strip(" |")
            continue
        if not args.dry_run:
            d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                          ay[left]["start"], best, args.bitrate)
            d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                          best, ay[right]["end"], args.bitrate)
            ay[left].update(end=best, duration=round(d1, 3))
            ay[right].update(start=best, duration=round(d2, 3))
        if row is not None:
            row.update(time=best, status="SNAP",
                       note="SNAP: moved %+.3f s from %.3f to the deepest point (%.1f dB -> %.1f dB)"
                            % (best - t0, t0, cur, float(dbs[j])))
        # the snap is a decision like any other: without a record of it, a later
        # boundary_fix re-places the boundary from words.json and the snap is lost
        with open(jl_path, "a", encoding="utf-8") as jl2:
            jl2.write(json.dumps({"boundary": k, "time": best, "old_time": t0,
                                  "level": round(float(dbs[j]), 1), "decision": "snap"},
                                 ensure_ascii=False) + "\n")
        moved += 1
        snapped += 1
    if snapped:
        print("surah %d: snapped %d moved boundary(ies) to the deepest point" % (args.surah, snapped), flush=True)

    # The manifest is written from ay[], so ay[] is the record. The madd move and the
    # snap each cut and update ay[] in their own step; if a run dies between the two,
    # or a snap keeps the manifest time while writing an older cut, the file and the
    # record drift apart and the duration gate cannot see it (the span still matches).
    # Re-cut every boundary this run touched from ay[] so the files are, byte for byte,
    # the times that are about to be written.
    if not args.dry_run and moved:
        touched = set()
        for r in rows:
            if str(r.get("moved", "")) in ("madd_end", "boundary_fix") or \
                    str(r.get("status", "")).upper() in ("SNAP", "SNAP_NONE", "MAWSUL"):
                if str(r.get("boundary", "")).isdigit():
                    touched.add(int(r["boundary"]))
        for k in sorted(touched - pins):
            left, right = k - 1 + offset, k + offset
            if not (0 <= left < len(ay) and 0 <= right < len(ay)):
                continue
            d1 = cut_file(src, os.path.join(args.out, ay[left]["file"]),
                          ay[left]["start"], ay[left]["end"], args.bitrate)
            d2 = cut_file(src, os.path.join(args.out, ay[right]["file"]),
                          ay[right]["start"], ay[right]["end"], args.bitrate)
            ay[left]["duration"] = round(d1, 3)
            ay[right]["duration"] = round(d2, 3)
        print("surah %d: re-cut %d touched boundary pair(s) at the recorded times"
              % (args.surah, len(touched)), flush=True)

    if args.dry_run:
        print("surah %d: %d boundary(ies) would move" % (args.surah, moved))
        return
    if not moved and not log and not repaired:
        print("surah %d: nothing to change" % args.surah)
        return

    manifest["total_duration"] = round(sum(a["duration"] for a in ay), 3)
    manifest["source_duration"] = round(ay[-1]["end"] - manifest.get("s0", ay[0]["start"]), 3)
    json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(rep_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

    # the energy audit for every boundary this pass looked at
    allrec = list(done.values()) + log
    with open(os.path.join(args.out, "madd.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for rec in sorted(allrec, key=lambda d: int(d["boundary"])):
            w.writerow({k: rec.get(k, "") for k in FIELDS})
    print("surah %d: %d boundary(ies) moved, total %.3fs = last end - s0 %.3fs"
          % (args.surah, moved, manifest["total_duration"], manifest["source_duration"]))


if __name__ == "__main__":
    main()
