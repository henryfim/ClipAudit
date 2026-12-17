"""Render and actually decode controlled MP4s. These are synthetic slides.

The center of the slide is a handwritten digit. Its onset and exposure vary.
Audio is brought to the moment of exposure, except in explicit lag probes.
The image selector takes decoded frames only; no caption, sound or timing keys.
"""

import argparse
import base64
from io import BytesIO
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.signal import resample_poly

from .recheck import subset
from .sources import SPEAKERS, audio_key, dump, fetch, load_audio, read_img, sha
from .vlm import PROMPT, ask, render
from .wording import NoReuse

FPS = 20
COUNT = 48
SR = 16000


def encode(frame, pcm, start=9, length=26, *, lag=0, empty_window=False):
    """H.264 + AAC, 2.4 s. Apply only amplitude scaling and length capping to speech."""
    audio = np.zeros(COUNT * SR // FPS, dtype="float32")
    if pcm is not None:
        sample = resample_poly(pcm.astype("f4"), 2, 1)
        sample *= 0.77 / max(1.0, np.abs(sample).max())
        offset = max(0, (start + lag + 1) * SR // FPS)
        count = max(0, min(len(sample), len(audio) - offset))
        audio[offset : offset + count] = sample[:count]
    white = np.full((224, 224, 3), 255, dtype="u1")
    image = white if frame is None else np.asarray(render(frame.ravel()))
    tmp = BytesIO()
    with av.open(tmp, mode="w", format="mp4") as c:
        v = c.add_stream("libx264", rate=FPS)
        v.width = v.height = 224
        v.pix_fmt = "yuv420p"
        v.thread_count = 1
        v.options = {"crf": "27", "preset": "veryfast", "tune": "stillimage"}
        a = c.add_stream("aac", rate=SR)
        a.layout = "mono"
        a.bit_rate = 48000
        for t in range(COUNT):
            alpha = 0 if empty_window else np.clip(min(t - start, start + length - t) / 3.0, 0, 1)
            pixels = (white * (1 - alpha) + image * alpha).round().astype("u1")
            pic = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            pic.pts = t
            for p in v.encode(pic):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        for i in range(0, len(audio), 1024):
            f = av.AudioFrame.from_ndarray(audio[None, i : i + 1024], format="flt", layout="mono")
            f.sample_rate = SR
            f.pts = i
            for p in a.encode(f):
                c.mux(p)
        for p in a.encode():
            c.mux(p)
    return tmp.getvalue()


def decode(data):
    with av.open(BytesIO(data)) as c:
        assert c.streams.video[0].codec_context.name == "h264"
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    with av.open(BytesIO(data)) as c:
        assert c.streams.audio[0].codec_context.name == "aac"
        audio = np.concatenate([f.to_ndarray().flatten() for f in c.decode(audio=0)])[
            : SR * COUNT // FPS
        ]
    assert len(frames) == COUNT and len(audio) == SR * COUNT // FPS
    return np.stack(frames), audio


def choose(frames):
    # Known layout: dark ink on white. Never use this heuristic on arbitrary scenes.
    places = np.rint(np.linspace(0.1, 0.9, 5) * (len(frames) - 1)).astype(int)
    scores = np.maximum(0, 240.0 - frames[places, 24:-24, 24:-24, :].astype("f4")).mean((1, 2, 3))
    return int(places[np.argmax(scores)]), places.tolist(), [round(float(s), 3) for s in scores]


def imguri(pixels):
    b = BytesIO()
    Image.fromarray(pixels).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def protocol(j):
    rng = np.random.default_rng(2200 + j)
    length = int(rng.integers(13, 30))
    start = int(rng.integers(0, COUNT - length + 1))
    return start, length


def run(cache, out, port, render_dir=None):
    fetch(cache)
    _, test = read_img(cache)
    pcm = load_audio(cache)
    session = NoReuse()
    session.trust_env = False
    url = f"http://127.0.0.1:{int(port)}"
    model = session.get(url + "/v1/models", timeout=10).json()["data"][0]["id"]
    assert "qwen" in model.lower()
    rows = []
    if render_dir:
        render_dir.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(subset(test)):
        gold = int(test[i, 64])
        name = audio_key(gold, SPEAKERS[j % 6], 2 * (j % 10) + 1)
        start, length = protocol(j)
        data = encode(test[i, :64].reshape(8, 8), pcm[name], start, length)
        frames, wave = decode(data)
        best, pts, scores = choose(frames)
        variants = {"mid": len(frames) // 2, "ink": best}
        row = dict(
            row=i,
            recording=name,
            gold=gold,
            exposure=[start, length],
            bytes=len(data),
            sha256=sha(data),
            audio_rms=round(float(np.sqrt(np.mean(wave**2))), 5),
            candidates=pts,
            scores=scores,
            selected=best,
        )
        for mode in ["mid", "ink"] if j % 2 else ["ink", "mid"]:
            frame = frames[variants[mode]]
            row[mode] = ask(session, url, imguri(frame), PROMPT)
            row[mode + "_visible"] = bool(np.mean(frame < 230) > 0.025)
        rows.append(row)
        if render_dir:
            (render_dir / f"{i}.mp4").write_bytes(data)
        if len(rows) % 20 == 0:
            print("Decoded and tested", len(rows), flush=True)
    summary = {k: sum(r[k] == r["gold"] for r in rows) for k in ["mid", "ink"]}
    summary.update({k + "_visible": sum(r[k + "_visible"] for r in rows) for k in ["mid", "ink"]})
    summary.update(
        n=len(rows),
        bytes=sum(r["bytes"] for r in rows),
        helped=sum(r["mid"] != r["gold"] and r["ink"] == r["gold"] for r in rows),
        hurt=sum(r["mid"] == r["gold"] and r["ink"] != r["gold"] for r in rows),
    )
    dump(
        out,
        dict(
            model=model,
            summary=summary,
            prompt=PROMPT,
            rows=rows,
            note="100 synthetic slide videos, same UCI images as recheck. Single-frame VLM. Audio stream decoded, not sent to VLM. No independent corpus claim.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/video.json"))
    ap.add_argument("--port", type=int, default=18876)
    ap.add_argument("--render-dir", type=Path)
    a = ap.parse_args()
    run(a.cache, a.out, a.port, a.render_dir)
