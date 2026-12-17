"""Re-fit the visual + speech classifier with an exported human review file."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .corpus import Dataset
from .curate import Embedder, screen
from .dashboard import signature
from .experiment import feature_set, train_eval
from .sources import dump


def validate(obj, manifest):
    if obj.get("schema") != "clipaudit.review.v1" or obj.get("manifest_sha256") != manifest:
        raise ValueError("review export and three saved manifests must match")
    labs = obj.get("labels")
    if not isinstance(labs, dict) or not labs:
        raise ValueError("no labels")
    if not all(type(v) is int and 0 <= v <= 9 for v in labs.values()):
        raise ValueError("labels must be integers in [0,9]")
    return labs


def apply(labels, cache, results, out):
    sig = signature(results)
    labs = validate(json.loads(labels.read_text("utf8")), sig)
    data = Dataset(cache)
    used = set()
    report = []
    with threadpool_limits(1):
        for n in range(3):
            c = data.fold(n)
            enc = Embedder(c.anchor, c.anchor_y)
            d = screen(c.train, enc)
            rows = [c.train[j] for j in d.source_index]
            choices = {rows[i].key: i for i in d.keep}
            import csv

            with (results / f"fold{n+1}.csv").open(encoding="utf-8") as stream:
                current = {r["id"]: r for r in csv.DictReader(stream)}
            if set(choices) != {
                i for i, r in current.items() if r["action"] in ("keep", "quarantine")
            }:
                raise ValueError("recomputed eligibility differs. Rerun experiment and dashboard.")
            for key, i in choices.items():
                t = c.truth[d.source_index[i]]
                if t.voice_source != current[key]["recording"] or t.image_index != int(
                    current[key]["image_row"]
                ):
                    raise ValueError("manifest and regenerated source mismatch")
            target = d.captions.copy()
            changed = 0
            here = set(choices) & set(labs)
            for key in sorted(here):
                i = choices[key]
                changed += int(target[i] != labs[key])
                target[i] = labs[key]
                used.add(key)
            X, Z = feature_set(enc, rows, c.test)["av"]
            scores = [train_eval(X, Z, c.test_y, d.keep, y, 0.5) for y in (d.captions, target)]
            report.append(
                dict(
                    fold=n + 1,
                    reviewed=len(here),
                    changed=changed,
                    before=scores[0]["macro_f1"],
                    after=scores[1]["macro_f1"],
                    delta=scores[1]["macro_f1"] - scores[0]["macro_f1"],
                )
            )
    if set(labs) != used:
        raise ValueError("unknown, missing or duplicate sample ID")
    dump(
        out,
        dict(
            signature=sig,
            folds=report,
            note="Both branches are deduplicated and reweighted. Only exported labels change. Equal scores are valid.",
        ),
    )
    for r in report:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/feedback.json"))
    a = p.parse_args()
    apply(a.labels, a.cache, a.results, a.out)
