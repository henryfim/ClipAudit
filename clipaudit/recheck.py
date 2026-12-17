"""Follow-up: give every NEW image all three treatments, with balanced order.

Stage one had hint validity confounded with which half of the images was
used. Do not tune the prompt. Hold out 100 more images, one set for all arms.
"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import requests

from .sources import dump, fetch, read_img
from .vlm import HINT, PROMPT, WEIGHTS, ask, summarize, target_ids, uri


def subset(test):
    return [int(i) for d in range(10) for i in np.flatnonzero(test[:, 64] == d)[160:170]]


def run(cache, out, port):
    fetch(cache)
    _, test = read_img(cache)
    rows = []
    session = requests.Session()
    session.trust_env = False
    url = f"http://127.0.0.1:{int(port)}"
    model = session.get(url + "/v1/models", timeout=10).json()["data"][0]["id"]
    assert "qwen" in model.lower()
    targets = subset(test)
    assert set(targets).isdisjoint(target_ids(test))
    orders = list(permutations(["blind", "right", "wrong"]))
    for j, i in enumerate(targets):
        y = int(test[i, 64])
        # Rotated non-matching hint. Same rule for all labels within a block.
        wrong = (y + 1 + (j % 10) % 9) % 10
        prompts = {
            "blind": PROMPT,
            "right": HINT.format(y) + PROMPT,
            "wrong": HINT.format(wrong) + PROMPT,
        }
        img = uri(test[i])
        order = orders[j % 6]
        row = dict(row=i, gold=y, wrong_caption=wrong, order=order)
        for condition in order:
            row[condition] = ask(session, url, img, prompts[condition])
        rows.append(row)
        if (j + 1) % 20 == 0:
            print(j + 1, "of 100", flush=True)
    stats = {}
    for key in ["right", "wrong"]:
        cases = [
            dict(
                gold=r["gold"],
                blind=r["blind"],
                hinted=r[key],
                caption=r["gold"] if key == "right" else r["wrong_caption"],
            )
            for r in rows
        ]
        stats[key] = summarize(cases)["overall"]
    summary = dict(
        model=model,
        source="optdigits.tes",
        per_class_range="[160,170)",
        prompt=PROMPT,
        hint_prefix=HINT,
        weights=WEIGHTS,
        summary=stats,
        rows=rows,
    )
    dump(out, summary)
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/recheck.json"))
    ap.add_argument("--port", type=int, default=18876)
    a = ap.parse_args()
    run(a.cache, a.out, a.port)
