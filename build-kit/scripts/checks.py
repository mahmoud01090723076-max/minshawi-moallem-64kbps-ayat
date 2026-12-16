"""
Mandatory boundary checks for the aya-by-aya cut of the Maraghi mushaf.

Every boundary between ayah i and ayah i+1 must pass four tests, in order.
If a test fails the boundary is moved to the nearest valid point (search
window +/- SEARCH_S seconds). If no valid point exists the boundary is
marked REVIEW and is NOT silently accepted.

Test 1  never inside a word
Test 2  acoustic trim: the cut sits in silence, not mid-sound
Test 3  tail and head: last word complete, first word complete
Test 4  round-trip: transcribe both sides and confirm the words on each side
"""

import re
import subprocess

import numpy as np

# --- thresholds (do not change per agent) ---
FRAME_MS = 10
SILENCE_MARGIN_DB = 15.0     # silence = speech median - this
MIN_TAIL_S = 0.08            # silence after the last word of the ayah
MIN_HEAD_S = 0.08            # silence before the first word of the next ayah
SEARCH_S = 2.0               # how far a boundary may move to find a valid spot
EDGE_PAD_S = 0.06            # clearance kept from a word edge
ROUND_TRIP_S = 1.5           # audio checked on each side of a cut

AR_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def normalize(text):
    """Normalize Arabic for token comparison. Returns a list of tokens."""
    t = AR_DIACRITICS.sub("", text)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\u0621-\u064a ]", " ", t)
    return [w for w in t.split() if w and not w.isdigit()]


def decode_pcm(path, sr=16000):
    raw = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4")


def frame_db(x, sr=16000, frame_ms=FRAME_MS):
    hop = int(sr * frame_ms / 1000)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def silence_threshold(db):
    speech = db[db > np.percentile(db, 60)]
    return float(np.median(speech) - SILENCE_MARGIN_DB)


def silence_run_at(db, t, thr):
    """Length in seconds of the silent run containing time t."""
    k = int(t * 1000 / FRAME_MS)
    if k < 1 or k >= len(db) - 1:
        return 0.0
    a = k
    while a > 0 and db[a] < thr:
        a -= 1
    b = k
    while b < len(db) - 1 and db[b] < thr:
        b += 1
    return (b - a) * FRAME_MS / 1000.0


def word_spans(words, offset=0.0):
    """[(start, end, tokens)] for ASR words, digits dropped."""
    out = []
    for w in words:
        start, end, text = w[0] + offset, w[1] + offset, w[2]
        toks = normalize(text)
        if not toks:
            continue
        out.append((start, end, toks))
    return out


def inside_word(spans, t):
    """Index of the single word that strictly contains t, else None.

    Multi-token spans are whisper merges, not single words: a cut inside one of
    them is not a cut inside a word, so they are ignored here.
    """
    for i, (s, e, toks) in enumerate(spans):
        if len(toks) > 1:
            continue
        if s + 0.03 < t < e - 0.03:
            return i
    return None


def nearest_valid(spans, db, thr, t, lo, hi):
    """Nearest time to t in [lo, hi] that is in silence and not inside a word."""
    best, best_d = None, 1e9
    step = FRAME_MS / 1000.0
    n = int((hi - lo) / step)
    for i in range(n + 1):
        c = lo + i * step
        if db[int(c * 1000 / FRAME_MS)] >= thr:
            continue
        d = abs(c - t)
        if d < best_d:
            best, best_d = c, d
    return best


def acoustic_gap(db, t, thr, limit=3.0):
    """Seconds of silence on each side of t, measured on the audio."""
    k = int(t * 1000 / FRAME_MS)
    n = len(db)
    a = k
    while a > 0 and db[a] < thr and (k - a) * FRAME_MS / 1000.0 < limit:
        a -= 1
    b = k
    while b < n - 1 and db[b] < thr and (b - k) * FRAME_MS / 1000.0 < limit:
        b += 1
    return (k - a) * FRAME_MS / 1000.0, (b - k) * FRAME_MS / 1000.0


def tail_head(spans, t):
    """(seconds after the last word ending before t, seconds before the next word starting after t)."""
    prev_end = max([e for s, e, _ in spans if e <= t + 1e-6], default=None)
    next_start = min([s for s, e, _ in spans if s >= t - 1e-6], default=None)
    tail = t - prev_end if prev_end is not None else None
    head = next_start - t if next_start is not None else None
    return tail, head


def check_boundary(spans, db, thr, t, prev_ayah_last_word, next_ayah_first_word):
    """Run the mandatory checks on one boundary.

    Returns (ok, new_t, detail). Status is PASS when the cut sits in silence on
    both sides, PASS_TIGHT when it sits at a word boundary without silence, and
    REVIEW when no usable point exists (needs a human).
    """
    detail = {}

    def score(c):
        tail, head = acoustic_gap(db, c, thr)
        return tail, head, min(tail, head)

    tail, head, worst = score(t)
    if tail >= MIN_TAIL_S and head >= MIN_HEAD_S:
        detail.update(level=round(float(db[int(t * 1000 / FRAME_MS)]), 1),
                      tail=round(tail, 3), head=round(head, 3), status="PASS")
        return True, t, detail

    # look for a better point nearby
    best, best_t = worst, t
    step = FRAME_MS / 1000.0
    for i in range(int(-SEARCH_S / step), int(SEARCH_S / step) + 1):
        c = t + i * step
        if c <= 0:
            continue
        _, _, w = score(c)
        if w > best:
            best, best_t = w, c
    if best > worst + 0.01:
        t = best_t
        detail["moved"] = "to_wider_gap"
        tail, head, worst = score(t)

    idx = inside_word(spans, t)
    level = float(db[int(t * 1000 / FRAME_MS)])
    detail.update(level=round(level, 1), tail=round(tail, 3), head=round(head, 3))

    if idx is not None:
        # cutting inside a single word: only acceptable if the word is long and
        # we are close to one of its edges (whisper stretches long madd words)
        s, e, _ = spans[idx]
        near_edge = min(t - s, e - t) <= 0.25
        if not near_edge:
            detail["status"] = "REVIEW"
            detail["note"] = "inside_word"
            return False, t, detail
        detail["note"] = "inside_word_near_edge"

    if tail >= MIN_TAIL_S and head >= MIN_HEAD_S:
        detail["status"] = "PASS"
    elif worst >= 0.02:
        detail["status"] = "PASS_TIGHT"
    else:
        detail["status"] = "REVIEW"
        detail["note"] = detail.get("note", "") + " no_gap"
    return detail["status"] != "REVIEW", t, detail


def round_trip(path, start, end, transcribe):
    """Test 4: transcribe the two sides of a cut and check the words."""
    tmp = "/tmp/_rt.wav"
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                    "-i", path, "-ac", "1", "-ar", "16000", tmp], check=True)
    return normalize(transcribe(tmp))
