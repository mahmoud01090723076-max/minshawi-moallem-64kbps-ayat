#!/usr/bin/env python3
"""Segment a teacher-mushaf surah recording into sheikh / children units.

The recording alternates: the sheikh recites a verse chunk, then a children's
chorus repeats the same chunk.  The two voices are separated by pitch
(the sheikh ~165-270 Hz, the children ~350-520 Hz, roughly an octave apart),
measured with the cepstrum, which does not suffer from the octave errors of a
plain autocorrelation peak pick.

The pitch band differs from surah to surah (different transfers), so the two
centres are estimated per file with 2-means on log f0 instead of being fixed.

Output: units.json
  {"duration": s, "adult_hz": f, "kid_hz": f,
   "units": [[start, end, cls], ...]}      cls 1 = sheikh, 2 = children
"""
import json
import subprocess
import sys

import numpy as np

WIN = 0.064
HOP = 0.010
SIL_DB = -38.0


def decode(path, sr=16000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4"), sr


def frames(x, sr):
    win = int(WIN * sr)
    hop = int(HOP * sr)
    nfft = 1024
    nf = 1 + (len(x) - win) // hop
    w = np.hanning(win).astype(np.float32)
    db = np.zeros(nf, np.float32)
    f0 = np.zeros(nf, np.float32)
    lo, hi = int(sr / 520), int(sr / 110)
    BL = 1000
    for a in range(0, nf, BL):
        b = min(nf, a + BL)
        idx = np.arange(win)[None, :] + hop * np.arange(a, b)[:, None]
        fr = x[idx] * w
        db[a:b] = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1) + 1e-12) + 1e-12)
        S = np.abs(np.fft.rfft(fr, nfft)) + 1e-9
        c = np.fft.irfft(np.log(S), nfft)
        for i in range(b - a):
            s = c[i, lo:hi]
            pk = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
            if len(pk) == 0:
                continue
            vals = s[pk]
            j = pk[int(np.argmax(vals))]
            thr = 0.8 * vals.max()
            for k, kk in enumerate(pk):      # lowest quefrency peak near the max
                if vals[k] >= thr:
                    j = kk
                    break
            f0[a + i] = sr / (j + lo)
    return db, f0


def kmeans2(logf, iters=40):
    lo, hi = np.percentile(logf, 25), np.percentile(logf, 75)
    for _ in range(iters):
        mid = (lo + hi) / 2
        a, b = logf[logf < mid], logf[logf >= mid]
        if len(a) == 0 or len(b) == 0:
            break
        lo, hi = a.mean(), b.mean()
    return float(np.exp(lo)), float(np.exp(hi))


def medfilt(c, k):
    out = c.copy()
    h = k // 2
    for i in range(len(c)):
        A, B = max(0, i - h), min(len(c), i + h + 1)
        out[i] = np.bincount(c[A:B], minlength=3).argmax()
    return out


def build_units(cls, hs, f0=None):
    runs = []
    i = 0
    while i < len(cls):
        j = i
        while j < len(cls) and cls[j] == cls[i]:
            j += 1
        runs.append([i * hs, j * hs, int(cls[i])])
        i = j
    seq = []
    for s, e, c in runs:
        if c == 0:
            continue
        if seq and seq[-1][2] == c:
            seq[-1][1] = e
        else:
            seq.append([s, e, c])
    # drop too-short units, absorbing them into a neighbour
    changed = True
    while changed and len(seq) > 1:
        changed = False
        for k, (s, e, c) in enumerate(seq):
            if e - s < 0.9:
                if k > 0 and seq[k - 1][2] == c:
                    seq[k - 1][1] = e; seq.pop(k); changed = True; break
                if k < len(seq) - 1 and seq[k + 1][2] == c:
                    seq[k + 1][0] = s; seq.pop(k); changed = True; break
                if k > 0:
                    seq[k - 1][1] = e; seq.pop(k); changed = True; break
                else:
                    seq[1][0] = s; seq.pop(0); changed = True; break
    out = []
    for s, e, c in seq:
        if out and out[-1][2] == c:
            out[-1][1] = e
        else:
            out.append([s, e, c])
    if f0 is not None:
        for u in out:
            i0, i1 = int(u[0] / hs), max(int(u[0] / hs) + 1, int(u[1] / hs))
            sel = f0[i0:i1]
            sel = sel[(sel > 110) & (sel < 520)]
            u.append(round(float(np.median(sel)), 1) if len(sel) else 0.0)
    return out


def segment(path):
    x, sr = decode(path)
    db, f0 = frames(x, sr)
    hs = HOP
    voiced = (db > SIL_DB) & (f0 > 110) & (f0 < 520)
    if voiced.sum() < 50:
        raise SystemExit("not enough voiced frames")
    adult, kid = kmeans2(np.log(f0[voiced]))
    if kid / adult < 1.35:
        raise SystemExit("pitch clusters not separated: %.0f / %.0f Hz" % (adult, kid))
    mid = (adult * kid) ** 0.5
    cls = np.zeros(len(f0), np.int8)
    cls[voiced & (f0 < mid)] = 1
    cls[voiced & (f0 >= mid)] = 2
    cls = medfilt(cls, 21)
    units = build_units(cls, hs, f0)
    return dict(duration=len(x) / sr, adult_hz=round(adult, 1), kid_hz=round(kid, 1),
                units=[[round(u[0], 2), round(u[1], 2), int(u[2])] + ([u[3]] if len(u) > 3 else [])
                       for u in units])


if __name__ == "__main__":
    res = segment(sys.argv[1])
    json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False)
    print("adult %.0f Hz  kids %.0f Hz  units %d  duration %.2f" %
          (res["adult_hz"], res["kid_hz"], len(res["units"]), res["duration"]))
    for k, (s, e, c) in enumerate(res["units"][:12]):
        print("%3d %s %7.2f %7.2f %5.2f" % (k, "A" if c == 1 else "K", s, e, e - s))
