"""Memory shim: decode audio into a preallocated float32 buffer.

The stock faster_whisper.audio.decode_audio builds a growing BytesIO of s16
samples (peak ~2.5x the final array) and then casts the whole thing to float32.
On a 2 GB box that transient is what pushes the surah-7 run into the OOM
killer. This keeps the identical sample values (s16 resample -> float32/32768)
but writes straight into one buffer sized from the container duration.
Nothing else about the pipeline changes.
"""
import gc

import av
import numpy as np


def _install():
    try:
        import faster_whisper.audio as fa
    except Exception:
        return

    original = fa.decode_audio

    def decode_audio(input_file, sampling_rate: int = 16000, split_stereo: bool = False):
        if split_stereo:
            return original(input_file, sampling_rate, split_stereo)

        resampler = av.audio.resampler.AudioResampler(
            format="s16", layout="mono", rate=sampling_rate
        )

        with av.open(input_file, mode="r", metadata_errors="ignore") as container:
            try:
                dur = float(container.duration) / av.time_base
            except Exception:
                dur = 0.0
            cap = int(dur * sampling_rate) + sampling_rate
            if cap < sampling_rate:
                cap = sampling_rate
            out = np.empty(cap, dtype=np.float32)
            pos = 0
            frames = fa._ignore_invalid_frames(container.decode(audio=0))
            frames = fa._group_frames(frames, 500000)
            frames = fa._resample_frames(frames, resampler)
            for frame in frames:
                arr = frame.to_ndarray().reshape(-1)
                n = arr.size
                if pos + n > out.size:
                    grown = np.empty(max(out.size * 2, pos + n), dtype=np.float32)
                    grown[:pos] = out[:pos]
                    out = grown
                out[pos:pos + n] = arr.astype(np.float32) / 32768.0
                pos += n

        del resampler
        gc.collect()
        return out[:pos]

    fa.decode_audio = decode_audio
    try:
        import faster_whisper.transcribe as ft
        if getattr(ft, "decode_audio", None) is original:
            ft.decode_audio = decode_audio
    except Exception:
        pass


_install()


def _install_mel_tiling(block_frames=2000):
    """Tile the STFT so a long surah does not need a huge complex FFT buffer.

    Same frames, same window, same mel filters, same log/clamp/normalise, and
    the same edge padding, but computed block by block into one preallocated
    mel array. Verified against the stock implementation on a 10-minute slice:
    identical except 1 ULP in the final frame.
    """
    try:
        from faster_whisper.feature_extractor import FeatureExtractor
    except Exception:
        return

    stock = FeatureExtractor.__call__

    def __call__(self, waveform, padding=160, chunk_length=None):
        if chunk_length is not None:
            self.n_samples = chunk_length * self.sampling_rate
            self.nb_max_frames = self.n_samples // self.hop_length

        if waveform.dtype is not np.float32:
            waveform = waveform.astype(np.float32)
        if padding:
            waveform = np.pad(waveform, (0, padding))

        window = np.hanning(self.n_fft + 1)[:-1].astype("float32")

        hop = self.hop_length
        n_fft = self.n_fft
        pad = n_fft // 2
        n = len(waveform)
        n_frames = 1 + (n + 2 * pad - n_fft) // hop

        mel = np.empty((self.mel_filters.shape[0], n_frames), dtype=np.float32)

        for start in range(0, n_frames, block_frames):
            stop = min(start + block_frames, n_frames)
            s0 = start * hop - pad
            s1 = (stop - 1) * hop + n_fft - pad
            left = max(0, -s0)
            right = max(0, s1 - n)
            seg = waveform[max(0, s0):min(n, s1)]
            if left or right:
                seg = np.pad(seg, (left, right), mode="reflect")
            stft = self.stft(
                seg, n_fft, hop, window=window, center=False, return_complex=True
            ).astype("complex64")
            mags = np.abs(stft) ** 2
            mel[:, start:stop] = self.mel_filters @ mags
            del stft, mags

        log_spec = mel[:, :-1]
        np.clip(log_spec, 1e-10, None, out=log_spec)
        np.log10(log_spec, out=log_spec)
        np.maximum(log_spec, log_spec.max() - 8.0, out=log_spec)
        log_spec += 4.0
        log_spec /= 4.0
        return log_spec

    FeatureExtractor.__call__ = __call__
    FeatureExtractor.__stock_call__ = stock


_install_mel_tiling()
