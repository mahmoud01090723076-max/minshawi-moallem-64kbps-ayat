#!/usr/bin/env python3
"""
Remove whisper's repetition loops from the word list before the boundaries are built.

whisper sometimes gets stuck and repeats a word or a short phrase: on surah 30 it said
«ومعاده / مواردات» over and over from 592.93 s to 605.69 s. That is not a gap, so
gap_audit never looks there, and the aligner then spreads ayah boundaries through the
stuck stretch and the round-trip check calls it REVIEW.

Repetition alone is not evidence: the Quran repeats words too. Surah 58 has «إلا هو»
three times in 58:7, «الشيطان» three times in 58:19 and «أو» three times in 58:22, and
all three are real recitation. A candidate counts as a loop only when the ASR says the
token more times than the Uthmani text of the ayahs covering that stretch says it.

    python3 scripts/loop_fix.py --surah 30 --audio J --text uthmani.json --out out/030

For every loop it re-transcribes the repetition plus 15 s either side with the pack's
settings (condition_on_previous_text=False, temperature fallback), drops the stuck
words, adds the new ones whose midpoint falls inside the stuck span, and leaves every
word outside that span untouched. It rewrites words.json, so run it after gap_audit.py:

    align_surah.py -> gap_audit.py -> loop_fix.py -> boundary_fix.py -> basmala_split.py
      -> round_trip_check.py -> tail_trim.py
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import align_surah as A
import checks
import gap_audit as G

WINDOW_CONTEXT = 15.0   # seconds re-transcribed either side of the stuck stretch
MAX_SPAN = 15.0         # occurrences must fall inside this many seconds
MIN_COUNT = 3           # a token or phrase said this many times is a candidate
TOL = 0.05
# a single short particle said three times in a few seconds is the Quran repeating
# itself or whisper splitting a joined word («الأخلاء» -> «الأخي لا»), not a loop
STOP = {"و", "في", "من", "لا", "ما", "ان", "او", "هو", "هي", "يا", "ثم", "قد",
        "علي", "الي", "عن", "مع", "كل", "بل", "لو", "اذ", "ولا", "فما"}


def tokenize(words):
    out = []
    for w in words:
        t = checks.normalize(w[2])
        out.append(t[0] if t else "")
    return out


def collapse(words, toks):
    """Join a run of identical adjacent tokens into one: whisper splits «ممن» in two.

    Surah 2:282 is said «ممن ترضون» and the ASR writes «من من ترضون»; counted as it
    stands that is a repetition of «من» that the text does not have, and the window
    gets re-transcribed for nothing. Adjacent identical tokens are merged into a
    single token spanning the whole run before anything is counted.
    """
    out_w, out_t = [], []
    for w, t in zip(words, toks):
        if out_t and t and t == out_t[-1]:
            out_w[-1] = [out_w[-1][0], float(w[1]), out_w[-1][2]]
        else:
            out_w.append([float(w[0]), float(w[1]), w[2]])
            out_t.append(t)
    return out_w, out_t


def find_loops(words, max_span=MAX_SPAN, min_count=MIN_COUNT):
    """Every token or 2-3 token phrase repeated min_count times inside max_span."""
    words, toks = collapse(words, tokenize(words))
    cands = []
    for n in (1, 2, 3):
        i = 0
        while i + n <= len(words):
            gram = toks[i:i + n]
            if not all(gram):
                i += 1
                continue
            if n == 1 and (gram[0] in STOP or len(gram[0]) < 3):
                i += 1
                continue
            occ = [i]
            j = i + n
            while j + n <= len(words) and float(words[j + n - 1][1]) - float(words[i][0]) <= max_span:
                if toks[j:j + n] == gram:
                    occ.append(j)
                    j += n
                else:
                    j += 1
            if len(occ) >= min_count:
                a = float(words[occ[0]][0])
                b = float(words[occ[-1] + n - 1][1])
                cands.append({"n": n, "gram": " ".join(gram), "count": len(occ),
                              "from": a, "to": b})
                i = occ[-1] + n
            else:
                i += 1
    # a longer phrase wins over the single tokens inside it
    cands.sort(key=lambda c: (-c["n"], -c["count"], c["from"]))
    kept = []
    for c in cands:
        if all(c["to"] <= k["from"] + TOL or c["from"] >= k["to"] - TOL for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: c["from"])
    return kept


def ayah_tokens(ayahs):
    return [checks.normalize(a) for a in ayahs]


def text_count(per_ayah, manifest, a, b, gram):
    """How many times the Uthmani text of the ayahs over [a, b] says this phrase."""
    idx = list(range(len(per_ayah)))
    if manifest and manifest.get("ayahs"):
        spans = [(float(x["start"]), float(x["end"])) for x in manifest["ayahs"]]
        hit = [i for i, (s, e) in enumerate(spans) if e > a - 2.0 and s < b + 2.0]
        if hit:
            # one ayah of margin either side: the manifest's own boundaries are built
            # from the same word list, so the ayah a stuck stretch is assigned to can
            # be off by one, and a real Quranic repetition then looks invented
            idx = range(max(0, min(hit) - 1), min(len(per_ayah), max(hit) + 2))
    toks = []
    for i in idx:
        toks += per_ayah[i]
    g = gram.split()
    n = len(g)
    return sum(1 for i in range(len(toks) - n + 1) if toks[i:i + n] == g)


def repair(words, src, a, b):
    """Drop the words inside the stuck span and put the fresh transcription there."""
    lo, hi = a - TOL, b + TOL
    keep = [w for w in words if not (lo <= (float(w[0]) + float(w[1])) / 2.0 <= hi)]
    w0 = max(0.0, a - WINDOW_CONTEXT)
    new = G.transcribe_window(src, w0, (b + WINDOW_CONTEXT) - w0)
    fresh = [w for w in new if lo <= (float(w[0]) + float(w[1])) / 2.0 <= hi]
    merged = sorted(G.merge_keep_old(keep, fresh), key=lambda w: (float(w[0]), float(w[1])))
    return merged, len(words) - len(keep), len(merged) - len(keep), fresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default="/data/quran/uthmani.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = os.path.join(args.audio, "%03d.mp3" % args.surah)
    words_path = os.path.join(args.out, "words.json")
    if not os.path.exists(words_path):
        sys.exit("missing %s (run align_surah.py first)" % words_path)
    data = json.load(open(words_path, encoding="utf-8"))
    raw_words = data["words"]
    first_before = min((float(w[0]) for w in raw_words), default=0.0)
    last_before = max((float(w[1]) for w in raw_words), default=0.0)
    words = G.clean_words(raw_words)
    n_before = len(words)
    ayahs, _ = A.load_text(args.text, args.surah)
    per_ayah = ayah_tokens(ayahs)
    man_path = os.path.join(args.out, "manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else None

    fixed, skipped, stuck = [], [], []
    for rnd in range(args.rounds + 1):
        cands = find_loops(words)
        loops = []
        for c in cands:
            n_text = text_count(per_ayah, manifest, c["from"], c["to"], c["gram"])
            if c["count"] > n_text:
                loops.append((c, n_text))
            else:
                skipped.append(dict(c, text=n_text))
        if not loops:
            print("surah %d: no repetition loop left (%d candidate(s) matched the text)"
                  % (args.surah, len(skipped)), flush=True)
            break
        if rnd == args.rounds:
            # the window was re-transcribed and came back the same: the audio says
            # it, so it is the ASR's phrasing and not a loop. Recorded, not blocking:
            # the boundary checks are what decide whether a surah can be uploaded.
            print("surah %d: %d repetition(s) survived re-transcription, left as is:"
                  % (args.surah, len(loops)))
            for c, n_text in loops:
                print("   %.2f-%.2f «%s» x%d in the ASR, x%d in the text"
                      % (c["from"], c["to"], c["gram"], c["count"], n_text))
            stuck.extend(dict(c, text=n_text) for c, n_text in loops)
            break
        for c, n_text in loops:
            print("  loop %.2f-%.2f «%s» x%d in the ASR, x%d in the text: re-transcribing"
                  % (c["from"], c["to"], c["gram"], c["count"], n_text), flush=True)
            if args.dry_run:
                continue
            words, dropped, added, fresh = repair(words, src, c["from"], c["to"])
            print("     dropped %d word(s), added %d: %s"
                  % (dropped, added, " ".join(x[2].strip() for x in fresh)[:90]), flush=True)
            fixed.append({"from": round(c["from"], 3), "to": round(c["to"], 3),
                          "gram": c["gram"], "count": c["count"], "text": n_text,
                          "dropped": dropped, "added": added})
        if args.dry_run:
            return 1

    if not fixed:
        print("surah %d: %d words, nothing rewritten" % (args.surah, n_before))
        return 0
    print("surah %d: fixed %d loop(s), %d -> %d words" % (args.surah, len(fixed), n_before, len(words)))
    if args.dry_run:
        return 0
    first_after = float(words[0][0]) if words else 0.0
    last_after = max((float(w[1]) for w in words), default=0.0)
    bad = []
    if first_after > 2.0 and first_after > first_before + 0.5:
        bad.append("first word at %.2fs (was %.2fs)" % (first_after, first_before))
    if last_after < last_before - 0.5:
        bad.append("last word ends at %.2fs (was %.2fs)" % (last_after, last_before))
    if bad:
        print("surah %d: REFUSING to write, %s; words.json left untouched"
              % (args.surah, "; ".join(bad)))
        return 1
    data["words"] = words
    data["spans"] = [[round(float(w[0]), 3), round(float(w[1]), 3), w[2].strip()] for w in words]
    data["loop_fix"] = {"fixed": fixed, "stuck": stuck, "skipped": [
        {"from": round(c["from"], 3), "to": round(c["to"], 3), "gram": c["gram"],
         "count": c["count"], "text": c["text"]} for c in skipped]}
    json.dump(data, open(words_path, "w", encoding="utf-8"), ensure_ascii=False)
    if manifest is not None:
        manifest["loop_fix"] = data["loop_fix"]
        json.dump(manifest, open(man_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
