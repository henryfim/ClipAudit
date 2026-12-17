"""Ablate VLM input size on the SAME video frames, holding selection fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .sources import dump, fetch, load_audio, read_img, sha
from .video import NoReuse, choose, decode, encode, imguri
from .vlm import PROMPT, ask, render


def run(cache, previous, out, port, render_dir=None):
    fetch(cache)
    _, test = read_img(cache)
    pcm = load_audio(cache)
    v = json.loads(previous.read_text("utf-8"))
    session = NoReuse()
    session.trust_env = False
    url = f"http://127.0.0.1:{int(port)}"
    model = session.get(url + "/v1/models", timeout=10).json()["data"][0]["id"]
    assert model == v["model"]
    rows = []
    for j, r in enumerate(v["rows"]):
        i = r["row"]
        f = render_dir / f"{i}.mp4" if render_dir else None
        data = (
            f.read_bytes()
            if f and f.exists()
            else encode(test[i, :64].reshape(8, 8), pcm[r["recording"]], *r["exposure"])
        )
        if sha(data) != r["sha256"]:
            raise ValueError("different MP4 encoding, regenerate the preceding video study first")
        frames, _ = decode(data)
        b = r["selected"]
        assert choose(frames)[0] == b
        source = render(test[i, :64])
        row = dict(
            row=i,
            gold=r["gold"],
            ink224=r["ink"],
            mae=float(abs(np.asarray(source, dtype=float) - frames[b]).mean()),
        )
        pair = {"ink448": Image.fromarray(frames[b]), "png448": source}
        for k in list(pair) if j % 2 else list(reversed(pair)):
            pic = pair[k].resize((448, 448), Image.Resampling.LANCZOS)
            row[k] = ask(session, url, imguri(np.asarray(pic)), PROMPT)
        rows.append(row)
        if (j + 1) % 20 == 0:
            print(j + 1, "cases", flush=True)
    summary = {k: sum(r[k] == r["gold"] for r in rows) for k in ["ink224", "ink448", "png448"]}
    summary.update(
        n=len(rows),
        mean_mae=float(np.mean([r["mae"] for r in rows])),
        helped=sum(r["ink224"] != r["gold"] and r["ink448"] == r["gold"] for r in rows),
        hurt=sum(r["ink224"] == r["gold"] and r["ink448"] != r["gold"] for r in rows),
    )
    dump(
        out,
        dict(
            model=model,
            prompt=PROMPT,
            summary=summary,
            rows=rows,
            note="Exploratory paired replay. Same videos, same selected frames, only resolution changed. Upsampling adds no new source details.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/resize.json"))
    p.add_argument("--prior", type=Path, default=Path("results/video.json"))
    p.add_argument("--port", type=int, default=18876)
    p.add_argument("--render-dir", type=Path)
    a = p.parse_args()
    run(a.cache, a.prior, a.out, a.port, a.render_dir)
