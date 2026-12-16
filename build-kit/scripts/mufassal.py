#!/usr/bin/env python3
"""
Make the disjoint letters at the start of a surah alignable.

The reciter says the letters out: «حاميم», «ألف لا ميم», «كاف ها يا عين صاد».
uthmani.json writes them joined: «حم», «الم», «كهيعص». The DP in align_surah.py
compares whole tokens, so it finds no match, ayah 1 comes out with no words of its
own, and the boundary is interpolated into the middle of the madd (on surah 41 that
gave a 0.25 s first file).

This module rewrites the ASR words before alignment, never the Uthmani text:

    words = align_surah.transcribe(...)
    words = mufassal.map_words(words)      # then build_boundaries as usual

A run of spoken letters is collapsed into the joined form with the time span of the
whole run, so the word the DP matches covers the full madd. Nothing else about the
pipeline changes.

Used by scripts/transcribe_long.py. A direct align_surah.py run does not go through
here; wrap it or call map_words on the transcribed words first.
"""

import checks

# spoken letter name -> letter, in normalized form (no hamza forms, ة -> ه)
LETTERS = {
    "الف": "ا", "اليف": "ا", "ألف": "ا", "لا": "ل", "لام": "ل", "ميم": "م",
    "صاد": "ص", "كاف": "ك", "ها": "ه", "يا": "ي", "عين": "ع", "سين": "س",
    "طا": "ط", "قاف": "ق", "نون": "ن", "حا": "ح", "را": "ر", "ر": "ر",
    # said as one word
    "حاميم": "حم", "ياسين": "يس", "طاها": "طه", "طاسين": "طس", "حمعسق": "حمعسق",
}

# the joined forms that appear in uthmani.json, after checks.normalize
JOINED = {"الم", "المص", "المر", "الر", "كهيعص", "طه", "طس", "طسم", "يس", "ص", "ق", "ن",
          "حم", "عسق", "حم عسق", "حمعسق"}

MAX_RUN = 6


def letter_of(token):
    """The single letter a spoken letter name stands for, or None."""
    if token in LETTERS:
        return LETTERS[token]
    if len(token) == 1 and token in "المصكهيوسطقنحعر":
        return token
    return None


def map_words(words):
    """Collapse spoken disjoint letters into the joined form, keeping their span."""
    toks = [checks.normalize(w[2]) for w in words]
    flat = [t[0] if t else "" for t in toks]
    out, i = [], 0
    while i < len(words):
        merged = None
        for n in range(min(MAX_RUN, len(words) - i), 1, -1):
            parts = [letter_of(t) for t in flat[i:i + n]]
            if any(p is None for p in parts):
                continue
            joined = "".join(parts)
            if joined in JOINED:
                merged = (joined, n)
                break
        if merged is None and flat[i] in JOINED:
            merged = (flat[i], 1)
        if merged is None and letter_of(flat[i]) and flat[i] not in JOINED:
            # a lone spoken letter name whose joined form is itself
            if letter_of(flat[i]) in JOINED:
                merged = (letter_of(flat[i]), 1)
        if merged is not None:
            name, n = merged
            out.append([float(words[i][0]), float(words[i + n - 1][1]), name])
            i += n
        else:
            out.append(words[i])
            i += 1
    return out
