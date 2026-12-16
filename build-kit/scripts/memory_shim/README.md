# memory_shim

Lets one surah be transcribed in a single pass on a small box (2 GB, no swap).

`sitecustomize.py` wraps two functions inside `faster_whisper` only:
`faster_whisper.audio.decode_audio` (decodes into one preallocated float32 buffer
instead of a growing BytesIO plus a full-size cast) and
`FeatureExtractor.__call__` (computes the mel in blocks). Sample values are
identical; the mel matches to within 1 ULP in the last column on a 600 s slice.
Peak RSS on a full 30 minute surah: about 1.47 GB instead of an OOM kill.

It does not touch the pack's scripts or the transcription settings.

## Use

    PYTHONPATH=/path/to/scripts/memory_shim python3 align_surah.py --surah 3 ...

Turn it off by unsetting PYTHONPATH. Nothing is installed, nothing is patched on
disk; the shim only applies when PYTHONPATH points at this directory.

## When it is not enough

The shim fixes memory, not wall-clock time. On a box that kills a command after
120 seconds, a full pass over a surah longer than about 8 minutes of audio still
cannot finish, so use `scripts/transcribe_long.py` for those.
