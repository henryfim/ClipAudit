"""Cross-check every headline result against traces, independently of the UI."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from clipaudit.corpus import Dataset
from clipaudit.experiment import pair_scores
from clipaudit.recheck import subset
from clipaudit.vlm import summarize, target_ids
from clipaudit.wording import measure, new_cases

R = Path(__file__).resolve().parents[1] / "results"


def report(name):
    return json.loads((R / (name + ".json")).read_text(encoding="utf-8"))


def test_aggregation_and_trace():
    d = report("experiment")
    allmiss = 0
    for f in d["folds"]:
        with (R / f"fold{f['fold']}.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        valid = [r for r in rows if r["action"] != "missing"]
        iso = [r for r in valid if r["action"] == "quarantine"]
        assert len(valid) == f["audit"]["complete"]
        assert len(iso) == f["audit"]["flagged"]
        assert sum(r["caption"] != r["audit_truth"] for r in iso) == f["audit"]["hit"]
        assert len([r for r in rows if r["selected"] == "1"]) == d["budget"]
        p = pair_scores([r["group"] for r in valid], [r["audit_group"] for r in valid])
        assert all(f["duplicates"][k] == p[k] for k in p)
        allmiss += len(rows) - len(valid)
        for t in ("audio", "av"):
            for arm in d["arms"][:-1]:
                mat = np.array(f["outcomes"][t][arm]["confusion"])
                assert mat.shape == (10, 10) and (mat.sum(1) == 50).all()
                assert np.mean(2 * np.diag(mat) / (mat.sum(1) + mat.sum(0))) == pytest.approx(
                    f["outcomes"][t][arm]["macro_f1"]
                )
    assert allmiss == d["totals"]["missing"]
    for task in ("av", "audio"):
        for arm in d["arms"]:
            for k in ("macro_f1", "tail_recall"):
                assert np.mean([f["outcomes"][task][arm][k] for f in d["folds"]]) == pytest.approx(
                    d["aggregate"][task][arm][k]
                )


def test_vlm_disjoint_and_order():
    a, b, c = [report(k) for k in ["qwen", "recheck", "wording"]]
    u = {x["row"] for x in a["rows"]}
    v = {x["row"] for x in b["rows"]}
    w = {x["row"] for x in c["rows"] if x["batch"] == "fresh"}
    assert len(u | v | w) == 240
    assert summarize(a["rows"]) == a["summary"]
    assert {r["row"] for r in c["rows"] if r["batch"] == "replay"} == v
    for batch in ("fresh", "replay"):
        assert measure([x for x in c["rows"] if x["batch"] == batch]) == c["summary"][batch]
    old = {r["row"]: r for r in b["rows"]}
    matches = sum(
        r[k] == old[r["row"]][s]
        for r in c["rows"]
        if r["batch"] == "replay"
        for k, s in [("blind", "blind"), ("caution_ok", "right"), ("caution_bad", "wrong")]
    )
    assert matches == c["matches_prior"]


def test_video_matrix():
    v, z = report("video"), report("resize")
    assert [r["row"] for r in v["rows"]] == [r["row"] for r in z["rows"]]
    assert v["summary"]["ink"] == z["summary"]["ink224"]
    for d, keys in [(v, ("mid", "ink")), (z, ("ink224", "ink448", "png448"))]:
        assert len(d["rows"]) == d["summary"]["n"] == 100
        for k in keys:
            assert sum(x[k] == x["gold"] for x in d["rows"]) == d["summary"][k]
    assert all(r["selected"] in r["candidates"] and r["audio_rms"] > 0 for r in v["rows"])


def test_benchmark_invariants():
    s = report("spark")
    assert not s["capacity_planning"]["measured"]
    for b in s["runs"]:
        assert b["input_rows"] == b["unique_ids"] + b["repeats"]
        assert b["input_rows"] // 10 == b["repeats"] and b["shuffle_exchanges"] >= 1
        assert b["elapsed_seconds"] > 0
        for k in ["input_rows", "unique_ids", "repeats", "missing_rows", "usable_sources"]:
            assert sum(g[k] for g in b["by_tag"]) == b[k]


@pytest.mark.skipif(
    not os.getenv("CLIPAUDIT_DATA"), reason="set CLIPAUDIT_DATA to a local dataset cache"
)
def test_materialized_provenance():
    data = Dataset(Path(os.environ["CLIPAUDIT_DATA"]))
    used_imgs, used_speech = set(), set()
    for i in range(3):
        f = data.fold(i)
        imgs, keys = map(set, zip(*f.test_sources))
        assert len(imgs) == len(keys) == 500
        assert not used_imgs & imgs and not used_speech & keys
        used_imgs.update(imgs)
        used_speech.update(keys)
        assert not keys & {t.voice_source for t in f.truth}
        assert not keys & {s for i, s in f.anchor_sources}
        assert len(f.anchor_sources) == 320
        assert all(k.split("_")[1] in f.held_out for k in keys)
    extra = set(target_ids(data.evalimg) + subset(data.evalimg) + new_cases(data.evalimg))
    assert len(used_imgs) == 1500 and len(extra) == 240 and not (extra & used_imgs)
