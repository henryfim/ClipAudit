"""Build the offline report from measured JSON, CSV and verified media sources."""

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .corpus import Dataset, material
from .curate import Embedder, screen
from .sources import sha
from .video import SR, choose, decode, encode, render

ASSETS = Path(__file__).resolve().parent.parent / "web"


def image_data(img, size=128):
    b = io.BytesIO()
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(b, "WEBP", quality=85, method=4)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def mp4(data):
    return "data:video/mp4;base64," + base64.b64encode(data).decode()


def signature(folder):
    h = hashlib.sha256()
    for j in [1, 2, 3]:
        text = (folder / f"fold{j}.csv").read_text(encoding="utf8").replace("\r\n", "\n")
        h.update(text.encode("utf8"))
    return h.hexdigest()


def envelope(audio, start, stop, bins=540):
    """Measure the min and max of each time bucket as percentages of peak."""
    peak = max(float(np.abs(audio).max()), 1e-6)
    parts = np.array_split(audio[start:stop], bins)
    edges = [[float(part.min()), float(part.max())] for part in parts]
    return {
        "from": round(start / SR, 5),
        "to": round(stop / SR, 5),
        "bounds": np.rint(np.array(edges) * 100 / peak).astype(int).tolist(),
    }


def wave_views(audio):
    # Keep timestamps relative to the original video even in the speech view.
    active = np.flatnonzero(np.abs(audio) > 0.015 * np.abs(audio).max())
    lo, hi = 0, len(audio)
    if active.size:
        lo = max(0, int(active[0]) - int(0.08 * SR))
        hi = min(len(audio), int(active[-1]) + int(0.10 * SR))
    if hi - lo < 540:
        lo, hi = 0, len(audio)
    return {
        "speech": envelope(audio, lo, hi),
        "full": envelope(audio, 0, len(audio)),
    }


def media_samples(data, folder):
    result = []
    for fold in range(3):
        corpus = data.fold(fold)
        with (folder / f"fold{fold+1}.csv").open(encoding="utf8") as stream:
            manifest = list(csv.DictReader(stream))
        d = screen(corpus.train, Embedder(corpus.anchor, corpus.anchor_y))
        loc = {int(n): i for i, n in enumerate(d.source_index)}
        used = set()
        targets = [
            (
                "flag",
                lambda r: r["action"] == "quarantine"
                and r["audit_truth"] != r["caption"]
                and r["caption"] not in ("0", "1", "2"),
            ),
            (
                "false_alarm",
                lambda r: r["action"] == "quarantine" and r["audit_truth"] == r["caption"],
            ),
            ("miss", lambda r: r["action"] == "keep" and r["audit_truth"] != r["caption"]),
            (
                "ok",
                lambda r: r["action"] == "keep"
                and r["caption"] == r["audit_truth"]
                and r["visual"] != r["sound"],
            ),
            (
                "flag",
                lambda r: r["action"] == "quarantine"
                and r["audit_truth"] != r["caption"]
                and r["audit_truth"] in ("7", "8", "9"),
            ),
            (
                "ok",
                lambda r: r["action"] == "keep"
                and r["caption"] == r["audit_truth"]
                and r["visual"] == r["sound"] == r["caption"],
            ),
        ]
        for label, cond in targets:
            i = next(
                (
                    i
                    for i, r in enumerate(manifest)
                    if i not in used and cond(r) and len(corpus.train[i].pcm) <= 11500
                ),
                None,
            )
            if i is None:
                continue
            used.add(i)
            r = manifest[i]
            x = corpus.train[i]
            assert r["id"] == x.key and material(x)
            p = loc[i]
            data_bytes = encode(x.frame, x.pcm, 4, 40)
            frames, audio = decode(data_bytes)
            result.append(
                dict(
                    id=r["id"],
                    kind=label,
                    fold=fold + 1,
                    caption=int(r["caption"]),
                    target=int(r["audit_truth"]),
                    v=int(r["visual"]),
                    a=int(r["sound"]),
                    video=mp4(data_bytes),
                    frame=image_data(Image.fromarray(frames[18]), 180),
                    wave=wave_views(audio),
                    grid=x.frame.astype(int).ravel().tolist(),
                    recording=r["recording"],
                    visual=round(float(d.image[p].max()), 3),
                    speech=round(float(d.sound[p].max()), 3),
                    cluster=int(r["cluster"]),
                    priority=float(r["priority"]),
                )
            )
    return result


def filmstrip(data, assets, render_dir):
    films = []
    ids_by_size = {r["row"]: r for r in assets["resize"]["rows"]}
    for r in assets["video"]["rows"]:
        ix = r["row"]
        file = render_dir / f"{ix}.mp4" if render_dir else None
        raw = (
            file.read_bytes()
            if file and file.exists()
            else encode(
                data.evalimg[ix, :64].reshape(8, 8), data.wave[r["recording"]], *r["exposure"]
            )
        )
        if sha(raw) != r["sha256"]:
            raise ValueError(
                "MP4 differs from the inference run. Supply --render-dir or rerun the video study."
            )
        frames, audio = decode(raw)
        assert choose(frames)[0] == r["selected"]
        imgs = [image_data(Image.fromarray(frames[i]), 96) for i in r["candidates"]]
        films.append({**r, "clip": mp4(raw), "thumbs": imgs, "hi": ids_by_size[ix]["ink448"]})
    return films


def build(cache, results, output, render_dir=None):
    data = Dataset(cache)
    files = {
        f: json.loads((results / f"{f}.json").read_text("utf8"))
        for f in ["experiment", "spark", "qwen", "recheck", "wording", "video", "resize"]
    }
    with threadpool_limits(1):
        gallery = media_samples(data, results)
    films = filmstrip(data, files, render_dir)
    exemplar = next(
        r
        for r in films
        if r["mid"] != r["gold"]
        and r["ink"] == r["gold"]
        and r["hi"] == r["gold"]
        and not r["mid_visible"]
    )
    films.sort(key=lambda x: x["row"] != exemplar["row"])
    # Keep granular counts for the per-fold sample weighting calculator.
    for n, f in enumerate(files["experiment"]["folds"]):
        with (results / f"fold{n+1}.csv").open(encoding="utf8") as stream:
            freq = np.bincount(
                [int(r["caption"]) for r in csv.DictReader(stream) if r["action"] == "keep"],
                minlength=10,
            )
        f["selectedCounts"] = freq.tolist()
    for row in files["wording"]["rows"]:
        row["img"] = image_data(render(data.evalimg[row["row"], :64]))
    bundle = dict(
        exp=files["experiment"],
        spark=files["spark"],
        prompt=files["wording"],
        pilot=files["qwen"]["summary"],
        paired=files["recheck"]["summary"],
        film=files["video"]["summary"],
        resize=files["resize"]["summary"],
        gallery=gallery,
        films=films,
        signature=signature(results),
    )
    src = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "</", "<\\/"
    )
    html = (
        (ASSETS / "index.html")
        .read_text("utf-8")
        .replace("/* STYLE */", (ASSETS / "style.css").read_text("utf-8"))
        .replace("/* APP */", (ASSETS / "app.js").read_text("utf-8"))
        .replace("/* DATA */", src)
    )
    assert all(t not in html for t in ["/* DATA */", "/* STYLE */", "/* APP */"])
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html, encoding="utf-8", newline="\n")
    print("gallery:", len(gallery), "films:", len(films), "bytes:", output.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("ClipAudit.html"))
    ap.add_argument("--render-dir", type=Path)
    args = ap.parse_args()
    build(args.cache, args.results, args.out, args.render_dir)
