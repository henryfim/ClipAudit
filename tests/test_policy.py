"""Fast tests. No network, credentials, JVM or language model are required."""

from dataclasses import replace

import numpy as np
import pytest

from clipaudit.corpus import Record, caption, material, tag
from clipaudit.curate import Groups, corrected_indices, neighbors, sample_plan, screen
from clipaudit.experiment import pair_scores
from clipaudit.feedback import validate
from clipaudit.sources import cepstrum
from clipaudit.sparkbench import scale_plan
from clipaudit.video import COUNT, FPS, SR, choose, decode, encode
from clipaudit.vlm import summarize


def wave():
    t = np.arange(3200) / 8000
    return (25000 * np.sin(2 * np.pi * 440 * t)).astype("i2")


def make(n=0):
    pcm = wave()
    return Record(
        str(n),
        np.random.default_rng(n).integers(0, 17, size=(8, 8), dtype="u1"),
        pcm,
        cepstrum(pcm),
        caption(n % 10),
    )


def test_caption():
    assert [tag(caption(i)) for i in range(10)] == list(range(10))
    assert tag("unexpected") == -1 and tag(None) == -1


@pytest.mark.parametrize("field", ["frame", "pcm", "caption", "mfcc"])
def test_incomplete(field):
    assert not material(replace(make(), **{field: None}))


def test_no_bad_mfcc_from_zero_or_short():
    for n in [1, 10, 2000]:
        a = cepstrum(np.zeros(n, dtype="i2"))
        assert a.shape == (104,) and np.isfinite(a).all()


def test_dedup_and_exclusion():
    src = make()
    v = replace(src, pcm=np.rint(src.pcm * 0.8).astype("i2"))
    v = replace(v, mfcc=cepstrum(v.pcm))
    other = replace(src, pcm=src.pcm[::-1], mfcc=-src.mfcc)
    ids, h = neighbors([src, replace(src, key="other", caption=caption(3)), v, other])
    assert ids.tolist() == [0, 0, 0, 3]
    assert h["exact"] == 1 and h["near"] == 1


def test_connected_group_transitivity():
    g = Groups(5)
    g.union(3, 4)
    g.union(3, 2)
    g.union(4, 0)
    assert [g.find(i) for i in range(5)] == [0, 1, 0, 0, 0]


def test_screen_requires_consensus_and_threshold():
    class Encoder:
        def encode(self, rows):
            a = np.eye(10)[np.arange(len(rows)) % 10].copy()
            b = a.copy()
            # low-confidence disagreement must not be quarantined
            a[1] = 0.06
            a[1, 1] = 0.46
            # two disagreeing predictions must not be quarantined
            b[2] = np.eye(10)[5]
            return a, b

    r = [make(i) for i in range(20)]
    for i in (0, 1, 2):
        r[i] = replace(r[i], caption=caption(9))
    d = screen(r, Encoder())
    assert np.where(d.suspect)[0].tolist() == [0]
    assert corrected_indices(d, 1).tolist() == [0]


def test_reweight():
    y = np.array([0] * 16 + list(range(1, 10)))
    w, p = sample_plan(y, 0.5)
    assert w.mean() == pytest.approx(1)
    assert p[0] / p[1] == pytest.approx(4)
    assert sample_plan(y, 1)[1] == pytest.approx(np.ones(10) / 10)
    with pytest.raises(ValueError):
        sample_plan(np.array([2, 3]))


def test_pair_counts_include_transitive_errors():
    stats = pair_scores([0, 0, 0, 1], [1, 1, 2, 2])
    assert stats["tp"] == 1 and stats["pred"] == 3 and stats["actual"] == 2


def test_counterfactual():
    rows = [dict(blind=0, hinted=1, gold=0, caption=1), dict(blind=1, hinted=0, gold=0, caption=0)]
    s = summarize(rows)
    assert s["overall"]["newly_correct"] == s["overall"]["newly_wrong"] == 1
    assert s["wrong_hint"]["hint_followed"] == 1


def test_video_roundtrip():
    data = encode(make().frame, wave(), start=25, length=20)
    frames, w = decode(data)
    i, points, scores = choose(frames)
    assert frames.shape == (COUNT, 224, 224, 3)
    assert len(w) == COUNT * SR // FPS and w.std() > 0.01
    assert i in points and len(scores) == 5 and 25 < i < 45
    assert frames[24].mean() > 250


def test_capacity_and_negative_input():
    p = scale_plan()
    assert not p["measured"] and p["descriptor_rows"] == 125_000_000
    assert p["descriptor_bytes"] == 64_000_000_000 and p["minimum_descriptor_parts"] == 239
    with pytest.raises(ValueError):
        scale_plan(mb=0)


def test_review_schema():
    good = dict(schema="clipaudit.review.v1", manifest_sha256="check", labels={"F1-0001": 3})
    assert validate(good, "check") == good["labels"]
    for lab in [10, True, None, -1, "3"]:
        with pytest.raises(ValueError):
            validate({**good, "labels": {"F1-0001": lab}}, "check")
    with pytest.raises(ValueError):
        validate(good, "wrong")
