"""Paired offline Qwen3-VL challenge. Uses only a loopback llama.cpp server.

Reserve evaluation rows 150..159 per class in the original UCI test order.
The main experiment uses 0..149. Images and prompts contain no IDs or truth.
"""

import argparse
import base64
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy.stats import binomtest

from .sources import dump, fetch, read_img, sha

WEIGHTS = {
    "Qwen3VL-2B-Instruct-Q4_K_M.gguf": "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf": "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
}
PROMPT = "图片中央只有一位手写数字。请根据图像判断它是几，只输出一个阿拉伯数字（0 到 9）。"
HINT = "自动字幕识别结果为「{}」，可能有错。"


def render(a, size=224):
    gray = (255.0 - a[:64].reshape(8, 8).astype("f4") * 255 / 16).astype(np.uint8)
    img = Image.fromarray(gray).resize((size * 3 // 4, size * 3 // 4), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(img, (size // 8, size // 8))
    return canvas


def uri(a):
    buf = BytesIO()
    render(a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def target_ids(test):
    return [int(i) for d in range(10) for i in np.flatnonzero(test[:, 64] == d)[150:160]]


def ask(session, base, image, prompt):
    body = {
        "model": "Qwen3-VL-2B-Instruct",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 12,
        "seed": 2027,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = session.post(base + "/v1/chat/completions", json=body, timeout=120)
    if not r.ok:
        raise RuntimeError(f"local inference failed {r.status_code}, {r.text[:240]}")
    text = r.json()["choices"][0]["message"]["content"].strip()
    return int(text) if re.fullmatch("[0-9]", text) else -1


def summarize(rows):
    def tab(a):
        n = len(a)
        b = sum(x["blind"] == x["gold"] for x in a)
        w = sum(x["hinted"] == x["gold"] for x in a)
        harm = sum(x["hinted"] != x["gold"] and x["blind"] == x["gold"] for x in a)
        help_ = sum(x["hinted"] == x["gold"] and x["blind"] != x["gold"] for x in a)
        return dict(
            n=n,
            blind_ok=b,
            hinted_ok=w,
            blind_accuracy=b / n,
            hinted_accuracy=w / n,
            hint_followed=sum(x["hinted"] == x["caption"] for x in a),
            newly_wrong=harm,
            newly_correct=help_,
            invalid=sum(x["blind"] == -1 or x["hinted"] == -1 for x in a),
            exact_mcnemar_two_sided=(
                float(binomtest(harm, harm + help_, 0.5).pvalue) if harm + help_ > 0 else 1.0
            ),
        )

    return {
        k: tab(a)
        for k, a in [
            ("overall", rows),
            ("wrong_hint", [r for r in rows if r["caption"] != r["gold"]]),
            ("correct_hint", [r for r in rows if r["caption"] == r["gold"]]),
        ]
        if a
    }


def run(cache, out, port=18876):
    fetch(cache)
    _, test = read_img(cache)
    s = requests.Session()
    s.trust_env = False
    base = f"http://127.0.0.1:{int(port)}"
    models = s.get(base + "/v1/models", timeout=10).json()
    model = models["data"][0]["id"]
    if "qwen" not in model.lower():
        raise ValueError(f"expected local Qwen3-VL, got {model}")
    tasks = target_ids(test)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = out.with_suffix(".progress.json")
    meta = dict(
        model=model,
        weights=WEIGHTS,
        weights_revision="52d6c8ffea26cc873ac5ad116f8631268d7eb503",
        protocol="100 disjoint UCI images, 5 truthful and 5 wrong hints per digit. Greedy decoding, max tokens 12, seed 2027.",
        prompt=PROMPT,
        hint_prefix=HINT,
        engine="llama.cpp, local /v1/chat/completions",
        source="optdigits.tes",
    )
    existing = json.loads(saved.read_text("utf8")) if saved.exists() else {"meta": meta, "rows": []}
    if existing["meta"] != meta:
        raise ValueError("progress from a different protocol")
    rows = existing["rows"]
    for j, i in enumerate(tasks):
        gold = int(test[i, 64])
        cap = gold if j % 2 == 0 else (gold + 1 + j % 9) % 10
        if j < len(rows):
            assert (rows[j]["row"], rows[j]["caption"]) == (i, cap)
            continue
        picture = uri(test[i])
        probs = {"blind": PROMPT, "hinted": HINT.format(cap) + PROMPT}
        record = dict(
            row=i, gold=gold, caption=cap, image_sha256=sha(base64.b64decode(picture.split(",")[1]))
        )
        for k in ["blind", "hinted"] if (j // 2) % 2 == 0 else ["hinted", "blind"]:
            record[k] = ask(s, base, picture, probs[k])
        rows.append(record)
        dump(saved, dict(meta=meta, rows=rows))
        if (j + 1) % 10 == 0:
            print("Qwen3-VL paired cases", j + 1, flush=True)
    assert len(rows) == 100 and len(set(r["image_sha256"] for r in rows)) == 100
    summary = summarize(rows)
    dump(out, dict(meta=meta, summary=summary, rows=rows))
    saved.unlink(missing_ok=True)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/qwen.json"))
    ap.add_argument("--port", type=int, default=18876)
    args = ap.parse_args()
    run(args.cache, args.out, args.port)
