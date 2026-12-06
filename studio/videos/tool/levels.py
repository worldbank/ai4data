"""Measure the music against the voice in a recorded video, in speech and in pauses.

    .venv/bin/python video.py levels <piece> [--music-level 0.10 --duck-threshold 0.03 --duck-ratio 1.5]

The recorder leaves the narration (narration.wav), the music track (music.wav)
and the settings of the recording (settings.json) in out/<id>/. This script
normalises the narration as the recorder does, applies the gain and ducking of
the recording to the music, and reports, over half-second windows, the voice
level while it speaks, the music level under speech, and the music level in
the pauses. A flag replaces the recorded value, for trying another level. For
a recording made before settings.json was written, the script uses the
defaults of the tool. README section 7 gives the target: music about 25 dB
under the voice while it speaks.

Without a flag, the level under speech is written into the "recorded" field
of piece.json, unless the recording was made with --trial.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

import pieces
import settings as recording
from paths import OUT


def load(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        sw, ch, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype={2: np.int16, 4: np.int32}[sw]).astype(float)
    return data.reshape(-1, ch).mean(1) / (2 ** (8 * sw - 1)), rate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="video.py levels", description=__doc__.splitlines()[0])
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    ap.add_argument("--music-level", type=float)
    ap.add_argument("--duck-threshold", type=float)
    ap.add_argument("--duck-ratio", type=float)
    args = ap.parse_args(argv)
    piece = pieces.find(args.piece)
    args.folder = OUT / piece.id
    flagged = any(getattr(args, key) is not None for key in ("music_level", "duck_threshold", "duck_ratio"))
    recorded = args.folder / "settings.json"
    used = json.loads(recorded.read_text()) if recorded.exists() else recording.resolve()[0]
    for key in ("music_level", "duck_threshold", "duck_ratio"):
        if getattr(args, key) is None:
            setattr(args, key, used[key])
    print(f"gain {args.music_level}, duck threshold {args.duck_threshold}, duck ratio {args.duck_ratio}"
          f" ({'settings of the recording' if recorded.exists() else 'defaults of the tool'}, with any flag given)")
    with tempfile.TemporaryDirectory() as tmp:
        voice, music = Path(tmp) / "voice.wav", Path(tmp) / "music.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.folder / "narration.wav"), "-af",
                        "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000", "-c:a", "pcm_s16le", str(voice)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice), "-i", str(args.folder / "music.wav"),
                        "-filter_complex",
                        f"[1:a]aresample=48000,volume={args.music_level}[m];"
                        f"[m][0:a]sidechaincompress=threshold={args.duck_threshold}:ratio={args.duck_ratio}"
                        ":attack=60:release=700[md]",
                        "-map", "[md]", "-shortest", "-c:a", "pcm_s16le", str(music)], check=True)
        v, rate = load(voice)
        m, _ = load(music)
    n = min(len(v), len(m))
    win = rate // 2
    k = n // win
    rms = lambda a: np.sqrt((a[:k * win].reshape(k, win) ** 2).mean(1)) + 1e-9
    vr, mr = rms(v[:n]), rms(m[:n])
    speech = vr > 0.02
    db = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()))
    print(f"voice while speaking   {db(vr[speech]):6.1f} dB")
    print(f"music under speech     {db(mr[speech]):6.1f} dB  ({db(vr[speech]) - db(mr[speech]):.1f} dB under the voice)")
    print(f"music in pauses        {db(mr[~speech]):6.1f} dB")
    last = args.folder / "recording.json"
    if not flagged and last.exists() and not json.loads(last.read_text())["trial"]:
        pieces.update(piece, recorded={"music_db": round(float(db(vr[speech]) - db(mr[speech])), 1)})


if __name__ == "__main__":
    main()
