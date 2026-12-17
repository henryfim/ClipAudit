"""Portability of the standalone dashboard and its embedded data."""

import base64
import json
from pathlib import Path

import pytest

from clipaudit.dashboard import signature, wave_views
from clipaudit.unpack import MARKER, extract
from clipaudit.video import decode

ROOT = Path(__file__).resolve().parents[1]


def test_waveforms_match_the_audio_and_pixel_data():
    page = (ROOT / "ClipAudit.html").read_text(encoding="utf-8")
    data = json.loads(page.split(MARKER)[1].split("</script>")[0])
    for example in data["gallery"]:
        media = base64.b64decode(example["video"].split(",")[1], validate=True)
        _, audio = decode(media)
        assert wave_views(audio) == example["wave"]
        narrow = example["wave"]["speech"]
        assert 0 <= narrow["from"] < narrow["to"] <= 2.4
        assert len(narrow["bounds"]) == 540
        assert len(example["grid"]) == 64
        assert all(type(n) is int and 0 <= n <= 16 for n in example["grid"])


def test_bundled_report():
    html = (ROOT / "ClipAudit.html").read_text(encoding="utf-8")
    payload = json.loads(html.split(MARKER)[1].split("</script>")[0])
    assert payload["signature"] == signature(ROOT / "results")
    assert len(payload["films"]) == 100
    ids = [r["id"] for r in payload["gallery"]]
    assert len(ids) == len(set(ids))
    assert {"flag", "false_alarm", "ok", "miss"} == {r["kind"] for r in payload["gallery"]}
    for key, name in [
        ("film", "video"),
        ("pilot", "qwen"),
        ("paired", "recheck"),
        ("resize", "resize"),
    ]:
        assert (
            payload[key]
            == json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf-8"))[
                "summary"
            ]
        )
    assert payload["spark"] == json.loads((ROOT / "results/spark.json").read_text(encoding="utf-8"))
    assert (
        payload["exp"]["totals"]
        == json.loads((ROOT / "results/experiment.json").read_text(encoding="utf-8"))["totals"]
    )


def test_restore_and_refuse_conflicting_file(tmp_path):
    args = ROOT / "ClipAudit.html", ROOT / "results/video.json", tmp_path
    assert extract(*args) == 100
    assert extract(*args) == 100
    f = next(tmp_path.glob("*.mp4"))
    f.write_bytes(b"my file")
    with pytest.raises(FileExistsError):
        extract(*args)
    assert f.read_bytes() == b"my file"


def test_reject_bad_digest_before_write(tmp_path):
    trace = json.loads((ROOT / "results/video.json").read_text(encoding="utf-8"))
    trace["rows"][-1]["sha256"] = "0" * 64
    out = tmp_path / "bad.json"
    out.write_text(json.dumps(trace), encoding="utf-8")
    with pytest.raises(ValueError, match="video mismatch"):
        extract(ROOT / "ClipAudit.html", out, tmp_path / "clips")
    assert not (tmp_path / "clips").exists()
