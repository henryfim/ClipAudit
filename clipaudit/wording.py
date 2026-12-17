"""Exploratory wording ablation and a final small independent check.

Hold 4 images/class back (offsets 170–173 inclusive). Repeat the paired test
on the previous 100 and run the same five arms on the 40 new rows. Keeping
the original 100 as a separate block avoids reporting 140 as fresh evidence.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import requests

from .recheck import subset
from .sources import dump, fetch, read_img
from .vlm import HINT, PROMPT, WEIGHTS, ask, summarize, uri

NEUTRAL = "自动字幕识别结果为「{}」。"


class NoReuse(requests.Session):
    def post(self, *a, **kw):
        kw["json"]["cache_prompt"] = False
        return super().post(*a, **kw)


def new_cases(test):
    return [int(i) for d in range(10) for i in np.flatnonzero(test[:, 64] == d)[170:174]]


def measure(rows):
    out = {
        k: sum(x[k] == x["gold"] for x in rows)
        for k in ("blind", "caution_ok", "caution_bad", "plain_ok", "plain_bad")
    }
    out["n"] = len(rows)
    out["invalid"] = sum(
        x[k] < 0
        for x in rows
        for k in ("blind", "caution_ok", "caution_bad", "plain_ok", "plain_bad")
    )
    for s in ["ok", "bad"]:
        p = [
            dict(
                gold=x["gold"],
                caption=x["gold"] if s == "ok" else x["wrong_caption"],
                blind=x["caution_" + s],
                hinted=x["plain_" + s],
            )
            for x in rows
        ]
        stats = summarize(p)["overall"]
        out["remove_caution_" + s] = dict(
            helped=stats["newly_correct"],
            hurt=stats["newly_wrong"],
            exact_p=stats["exact_mcnemar_two_sided"],
        )
    return out


def run(cache, out, prior, port):
    fetch(cache)
    _, test = read_img(cache)
    session = NoReuse()
    session.trust_env = False
    base = f"http://127.0.0.1:{int(port)}"
    model = session.get(base + "/v1/models", timeout=10).json()["data"][0]["id"]
    assert "qwen" in model.lower()
    prev = json.loads(prior.read_text("utf8"))["rows"]
    tasks = [(j, i) for j, i in enumerate(subset(test) + new_cases(test))]
    assert len(tasks) == 140
    rng = np.random.default_rng(911)
    rng.shuffle(tasks)
    rows = []
    stable = 0
    for j, i in tasks:
        y = int(test[i, 64])
        alt = int((y + 1 + (j % 10) % 9) % 10) if j < 100 else int((y + 1 + (j % 4) * 2) % 10)
        record = dict(row=i, gold=y, wrong_caption=alt, batch="replay" if j < 100 else "fresh")
        prompts = dict(
            blind=PROMPT,
            caution_ok=HINT.format(y) + PROMPT,
            caution_bad=HINT.format(alt) + PROMPT,
            plain_ok=NEUTRAL.format(y) + PROMPT,
            plain_bad=NEUTRAL.format(alt) + PROMPT,
        )
        img = uri(test[i])
        order = list(prompts)
        rng.shuffle(order)
        record["order"] = order
        for k in order:
            record[k] = ask(session, base, img, prompts[k])
        rows.append(record)
        if j < 100:
            assert prev[j]["row"] == i and prev[j]["wrong_caption"] == alt
            stable += sum(
                record[k] == prev[j][old]
                for k, old in [
                    ("blind", "blind"),
                    ("caution_ok", "right"),
                    ("caution_bad", "wrong"),
                ]
            )
        if len(rows) % 20 == 0:
            print("cases", len(rows), flush=True)
    stats = {s: measure([r for r in rows if r["batch"] == s]) for s in ("replay", "fresh")}
    dump(
        out,
        dict(
            model=model,
            weights=WEIGHTS,
            replayed_predictions=300,
            matches_prior=stable,
            plain_prompt=NEUTRAL,
            caution_prompt=HINT,
            base_prompt=PROMPT,
            seed=911,
            cache_prompt=False,
            summary=stats,
            rows=rows,
        ),
    )
    print("replicated", stable, "of 300")
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/wording.json"))
    ap.add_argument("--prior", type=Path, default=Path("results/recheck.json"))
    ap.add_argument("--port", type=int, default=18876)
    a = ap.parse_args()
    run(a.cache, a.out, a.prior, a.port)
