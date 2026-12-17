"""Controlled corpus generator. Truth never enters the curation API.

Images: UCI Optdigits. Speech: FSDD. Captions and pairings: synthetic.
A clip spec is a renderable record. Only demo clips are materialised as MP4.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .sources import (
    CHARS,
    SPEAKERS,
    WORDS,
    audio_key,
    cepstrum,
    embed,
    fetch,
    load_audio,
    read_img,
    sha,
)

SEED = 202712
TRAIN_COUNTS = (168, 152, 136, 114, 94, 78, 62, 46, 30, 18)


@dataclass(frozen=True, slots=True)
class Record:
    key: str
    frame: np.ndarray | None
    pcm: np.ndarray | None
    mfcc: np.ndarray | None
    caption: str | None


@dataclass(frozen=True, slots=True)
class Truth:
    digit: int
    image_index: int
    voice_source: str
    group: int
    variant: str
    defect: str


@dataclass(slots=True)
class Corpus:
    train: list[Record]
    truth: list[Truth]
    anchor: list[Record]
    anchor_y: np.ndarray
    test: list[Record]
    test_y: np.ndarray
    test_sources: list[tuple]
    held_out: list[str]
    anchor_sources: list[tuple]


def caption(y):
    return f"跟读练习 · {CHARS[y]} / {WORDS[y]}"


def tag(s):
    if s is not None:
        for n in range(10):
            if caption(n) == s:
                return n
    return -1


def material(x: Record):
    return x.frame is not None and x.pcm is not None and x.mfcc is not None and tag(x.caption) >= 0


def digest(x: Record):
    return sha(x.frame.tobytes() + x.pcm.astype("<i2", copy=False).tobytes())


class Dataset:
    def __init__(self, root: Path):
        fetch(root)
        self.img, self.evalimg = read_img(root)
        self.wave = load_audio(root)
        self.mfcc = embed(self.wave, root)
        # Includes cross-split raw content checks, beyond ID checks.
        assert not set(map(bytes, self.img[:, :64])) & set(map(bytes, self.evalimg[:, :64]))
        assert len(set(map(bytes, self.wave.values()))) == 3000

    def fold(self, num: int):
        if num not in range(3):
            raise ValueError("three two-speaker folds")
        rng = np.random.default_rng(SEED + num)
        held = list(SPEAKERS[2 * num : 2 * num + 2])
        seen = [s for s in SPEAKERS if s not in held]
        base = []
        anchor = []
        ay = []
        test = []
        ty = []
        test_sources = []
        a_sources = []

        def mk(i, k, y, testing=False):
            x = (self.evalimg if testing else self.img)[i, :64].reshape(8, 8).copy()
            return Record("", x, self.wave[k], self.mfcc[k], caption(y))

        for y, count in enumerate(TRAIN_COUNTS):
            image_pool = rng.permutation(np.flatnonzero(self.img[:, 64] == y))
            aud_pool = [audio_key(y, s, t) for t in range(50) for s in seen]
            # 8 labeled anchors per known speaker/class; hold them out of candidate training.
            for i, k in zip(image_pool[:32], aud_pool[:32]):
                anchor.append(mk(i, k, y))
                ay.append(y)
                a_sources.append((int(i), k))
            pool = rng.permutation(aud_pool[32:])[:count]
            for i, k in zip(image_pool[32 : 32 + count], pool):
                base.append((mk(i, str(k), y), int(i), str(k), y))
            # Disjoint windows across folds. The VLM challenge starts at offset 150.
            test_i = np.flatnonzero(self.evalimg[:, 64] == y)[50 * num : 50 * (num + 1)]
            test_k = [audio_key(y, s, t) for t in range(0, 50, 2) for s in held]
            for i, k in zip(test_i, test_k):
                test.append(mk(i, k, y, True))
                ty.append(y)
                test_sources.append((int(i), k))
        tmp = []
        for group, (x, i, k, y) in enumerate(base):
            err = "ok"
            if rng.random() < 0.055:
                err = str(rng.choice(["no_frame", "no_sound", "no_caption"]))
                if err == "no_frame":
                    x = replace(x, frame=None)
                elif err == "no_sound":
                    x = replace(x, pcm=None, mfcc=None)
                else:
                    x = replace(x, caption=None)
            elif rng.random() < 0.15:
                err = "caption_swap"
                # Half the swap attempts target digits 0/1; self-matches are moved on.
                wrong = int(rng.choice([0, 1])) if rng.random() < 0.5 else int(rng.integers(10))
                if wrong == y:
                    wrong = (wrong + 1) % 10
                x = replace(x, caption=caption(wrong))
            truth = Truth(y, i, k, group, "source", err)
            tmp.append((x, truth))
            p = rng.random()
            if p < 0.10:
                tmp.append((x, replace(truth, variant="exact")))
            elif p < 0.26 and material(x):
                # Same teaching clip mildly blurred/requantized, with an audio gain change.
                f = gaussian_filter(x.frame.astype("f4"), 0.39) + rng.normal(0, 0.40, (8, 8))
                f = np.rint(f).clip(0, 16).astype("u1")
                wave = np.rint(x.pcm.astype("f4") * 0.76).astype("i2")
                tmp.append(
                    (
                        replace(x, frame=f, pcm=wave, mfcc=cepstrum(wave)),
                        replace(truth, variant="near"),
                    )
                )
        # Shuffle to deny the policy access to generation order or variant type.
        rows = []
        audit = []
        for ix, j in enumerate(rng.permutation(len(tmp))):
            x, t = tmp[j]
            rows.append(replace(x, key=f"F{num+1}-{ix+1:04d}"))
            audit.append(t)
        assert len(set(t.voice_source for t in audit)) == len(base)
        assert set(t.voice_source for t in audit).isdisjoint(k for i, k in a_sources)
        assert set(t.image_index for t in audit).isdisjoint(i for i, k in a_sources)
        assert all(t.voice_source.split("_")[1] not in held for t in audit)
        assert len(anchor) == 320 and len(test) == 500
        return Corpus(
            rows, audit, anchor, np.array(ay), test, np.array(ty), test_sources, held, a_sources
        )
