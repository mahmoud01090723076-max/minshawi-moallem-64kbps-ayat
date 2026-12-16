"""
Locate the nda2islam spoken watermark at the end of a source file and return
the time where the recitation really ends.

The watermark ("تم تنزيل هذه المادة من موقع نداء الإسلام www.islam-call.com")
is the same recording in every file, so a normalized cross-correlation on the
last part of the file gives a sharp peak. Not every file has it (some end with
"صدق الله العظيم" instead), so the function returns None when there is no match
and the caller keeps the natural end of the file.
"""

import subprocess

import numpy as np

TEMPLATE_RANGE = (261.0, 273.4)   # seconds in the reference file A/078.mp3
SR = 4000


def _pcm(path, start=None, dur=None, sr=SR):
    cmd = ["ffmpeg", "-v", "quiet"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype="<f4")


def build_template(reference="/data/maraghi/A/078.mp3"):
    a, b = TEMPLATE_RANGE
    t = _pcm(reference, a, b - a)
    if t.size < SR:
        raise ValueError(
            "watermark template window %.1f-%.1fs is past the end of %s (%.1fs): "
            "this source carries no nda2islam watermark, pass --no-watermark"
            % (a, b, reference, t.size / float(SR))
        )
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-12)


def find_watermark(path, template, search_last=45.0, min_score=0.35):
    """Return (watermark_start, score) or (None, score) when there is no watermark."""
    total = float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", path], capture_output=True, text=True).stdout or 0)
    if total <= 0:
        return None, 0.0
    start = max(0.0, total - search_last - (TEMPLATE_RANGE[1] - TEMPLATE_RANGE[0]))
    x = _pcm(path, start, search_last + (TEMPLATE_RANGE[1] - TEMPLATE_RANGE[0]))
    if len(x) < len(template):
        return None, 0.0
    x = x - x.mean()
    n = len(template)
    # FFT based normalized cross-correlation
    size = 1
    while size < len(x) + n:
        size *= 2
    fx = np.fft.rfft(x, size)
    ft = np.fft.rfft(template[::-1], size)
    corr = np.fft.irfft(fx * ft, size)[n - 1:len(x)]
    energy = np.sqrt(np.convolve(x ** 2, np.ones(n), mode="valid"))
    score = corr / (energy + 1e-9)
    k = int(np.argmax(score))
    best = float(score[k])
    if best < min_score:
        return None, best
    wm_start = start + k / SR
    # recitation ends at the silence just before the watermark
    pre = _pcm(path, max(0, wm_start - 3.0), 3.0)
    hop = int(0.01 * SR)
    frames = pre[: len(pre) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
    thr = float(np.median(db) - 15)
    idx = len(db) - 1
    while idx > 0 and db[idx] < thr:
        idx -= 1
    return max(0.0, wm_start - 3.0) + (idx + 1) * 0.01, best
