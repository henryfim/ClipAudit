"""Pinned public data, stable splits, and source feature extraction.

No web requests are made when two verified archives are already cached.
The images and recordings were NOT captured together. Pairing is synthetic.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from scipy.fft import dct
from scipy.io import wavfile

FILES = {
    "optdigits.zip": (
        "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    ),
    "fsdd.zip": (
        "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1",
        "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a",
    ),
}
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
WORDS = "zero one two three four five six seven eight nine".split()
CHARS = "零一二三四五六七八九"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in FILES.items():
        file = cache / name
        if not file.exists():
            r = requests.get(url, timeout=(12, 180))
            r.raise_for_status()
            if sha(r.content) != checksum:
                raise ValueError(
                    f"Unexpected download hash for {name}. Review the dataset release."
                )
            file.write_bytes(r.content)
        if sha(file.read_bytes()) != checksum:
            raise ValueError(f"Archive checksum failed: {name}")


def read_img(cache: Path):
    with zipfile.ZipFile(cache / "optdigits.zip") as z:
        train, test = [
            np.loadtxt(BytesIO(z.read("optdigits." + suffix)), delimiter=",", dtype=np.uint8)
            for suffix in ("tra", "tes")
        ]
    assert train.shape == (3823, 65) and test.shape == (1797, 65)
    return train, test


def audio_key(digit, person, take):
    return f"{digit}_{person}_{take}.wav"


def load_audio(cache: Path):
    pcm = {}
    with zipfile.ZipFile(cache / "fsdd.zip") as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".wav") or "/recordings/" not in name:
                continue
            fs, x = wavfile.read(BytesIO(z.read(name)))
            if fs != 8000 or x.dtype != np.int16 or x.ndim != 1:
                raise ValueError("expected 8 kHz mono signed 16-bit wave")
            pcm[name.split("/")[-1]] = x
    assert len(pcm) == 3000
    return pcm


def segment(x):
    y = x.astype(np.float64)
    y -= y.mean()
    y /= max(1.0, np.max(np.abs(y)))
    active = np.flatnonzero(abs(y) > 0.055)
    if len(active) > 1:
        y = y[max(0, active[0] - 160) : active[-1] + 241]
    return np.pad(y, (96, max(96, 480 - len(y))))


def mel_matrix():
    # 32 triangular Mel bands, 8 kHz mono, 256-point FFT.
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    centers = 700 * (10 ** (np.linspace(mel(40), mel(3990), 34) / 2595) - 1)
    f = np.arange(129) * 8000 / 256
    return np.array(
        [
            np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b)))
            for a, b, c in zip(centers, centers[1:], centers[2:])
        ]
    )


MEL = mel_matrix()


def cepstrum(x):
    y = segment(x)
    y = np.r_[y[0], y[1:] - 0.96 * y[:-1]]
    frames = np.lib.stride_tricks.sliding_window_view(y, 200)[::80] * np.hanning(200)
    power = np.abs(np.fft.rfft(frames, 256)) ** 2
    bank = np.log(1.0e-6 + power @ MEL.T)
    c = dct(bank, axis=1, norm="ortho")[:, 1:14]
    # Pooled shape, temporal development and dynamics, 8 * 13 features.
    return np.concatenate(
        [
            c.mean(0),
            c.std(0),
            np.abs(np.diff(c, axis=0)).mean(0),
            *[v.mean(0) for v in np.array_split(c, 5)],
        ]
    ).astype("f4")


def embed(pcm, cache):
    file = cache / "mfcc-v1.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if z["names"].tolist() == list(pcm):
                return dict(zip(pcm, z["matrix"]))
    a = np.stack([cepstrum(x) for x in pcm.values()])
    np.savez(file, names=np.array(list(pcm)), matrix=a)
    return dict(zip(pcm, a))


def source_manifest():
    return {
        "archives": {n: {"source": u, "sha256": h} for n, (u, h) in FILES.items()},
        "image_train": 3823,
        "image_eval": 1797,
        "recordings": 3000,
        "speakers": SPEAKERS,
        "version": "1.0",
        "pairing": "synthetic by class, independent source collections",
    }


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
        )
        + "\n",
        encoding="utf-8",
    )
