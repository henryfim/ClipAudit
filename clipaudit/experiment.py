"""End-to-end policy ablations. Only this scoring harness sees injected truth."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from .corpus import SEED, TRAIN_COUNTS, Dataset, tag
from .curate import Embedder, corrected_indices, cross_retrieval, linear, sample_plan, screen
from .sources import dump, source_manifest

BUDGET = 32
DRAWS = 20
ARMS = ["intake", "unique", "filtered", "weighted", "triage", "uniform"]


def evaluate(y, pred):
    cm = confusion_matrix(y, pred, labels=range(10))
    recall = np.diag(cm) / cm.sum(1)
    return dict(
        acc=float((y == pred).mean()),
        macro_f1=float(f1_score(y, pred, average="macro", labels=range(10), zero_division=0)),
        tail_recall=float(np.mean(recall[7:10])),
        per_class=recall,
        confusion=cm,
    )


def pair_scores(a, b):
    def pairs(values):
        return sum(n * (n - 1) // 2 for n in Counter(values).values())

    tp = pairs(zip(a, b))
    pred = pairs(a)
    actual = pairs(b)
    return dict(
        tp=tp, pred=pred, actual=actual, precision=tp / max(1, pred), recall=tp / max(1, actual)
    )


def train_eval(X, Z, y_test, train_idx, labels, power=0):
    """Test labels enter only evaluate(), never fit() or the sampling policy."""
    y = labels[train_idx]
    w, mix = sample_plan(y, power)
    model = linear().fit(X[train_idx], y, sample_weight=w)
    return dict(n=len(y), mix=mix, **evaluate(y_test, model.predict(Z)))


def average(values):
    return {
        key: np.mean([v[key] for v in values], axis=0)
        for key in values[0]
        if key in ["n", "acc", "mix", "macro_f1", "tail_recall", "per_class"]
    }


def feature_set(encoder, rows, test):
    # Identical transforms and fixed solver across all policy branches.
    v, a = encoder.transform(rows)
    vt, at = encoder.transform(test)
    return {"av": (np.column_stack([v, a]), np.column_stack([vt, at])), "audio": (a, at)}


def audit_fold(data, fold, out):
    c = data.fold(fold)
    encoder = Embedder(c.anchor, c.anchor_y)
    d = screen(c.train, encoder)
    rows = [c.train[i] for i in d.source_index]
    G = np.array([c.truth[i].group for i in d.source_index])
    y = np.array([c.truth[i].digit for i in d.source_index])
    cap = d.captions
    complete = np.arange(len(rows))
    keep = d.keep
    accept = keep[~d.suspect[keep]]
    proposed = corrected_indices(d, BUDGET)
    # Model a fixed-cost review using known injected truth. This is a simulation.
    corrected = cap.copy()
    corrected[proposed] = y[proposed]
    plans = dict(
        intake=(complete, cap, 0),
        unique=(keep, cap, 0),
        filtered=(accept, cap, 0),
        weighted=(accept, cap, 0.5),
        triage=(keep, corrected, 0.5),
    )
    rng = np.random.default_rng(SEED + 100 + fold)
    choices = [rng.choice(keep, size=BUDGET, replace=False) for _ in range(DRAWS)]
    curves = {}
    for task, (X, Z) in feature_set(encoder, rows, c.test).items():
        arms = {k: train_eval(X, Z, c.test_y, *p) for k, p in plans.items()}
        trials = []
        for picks in choices:
            labs = cap.copy()
            labs[picks] = y[picks]
            trials.append(train_eval(X, Z, c.test_y, keep, labs, 0.5))
        arms["uniform"] = {
            **average(trials),
            "draws_macro_f1": [o["macro_f1"] for o in trials],
            "draws_tail_recall": [o["tail_recall"] for o in trials],
        }
        curves[task] = arms
    bad = cap != y
    flagged = d.suspect[keep]
    errors = bad[keep]
    hit = int((errors & flagged).sum())
    audit = dict(
        complete=len(rows),
        missing=len(c.train) - len(rows),
        unique=len(keep),
        filtered=len(accept),
        flagged=int(flagged.sum()),
        wrong=int(errors.sum()),
        hit=hit,
        false_positives=int(flagged.sum() - hit),
        missed=int(errors.sum() - hit),
        precision=hit / max(1, int(flagged.sum())),
        recall=hit / max(1, int(errors.sum())),
        budget=BUDGET,
        triage_found=int(bad[proposed].sum()),
        uniform_found=[int(bad[j].sum()) for j in choices],
        kmeans_nmi=float(normalized_mutual_info_score(y[keep], d.cluster[keep])),
        support=np.bincount(cap[keep], minlength=10),
        defects=Counter(t.defect for t in c.truth),
    )
    dup = pair_scores(d.group, G)
    dup.update({k: v for k, v in d.candidate_stats.items() if k != "edges"})
    query = cross_retrieval(encoder, c.test, c.test_y)
    # Save a complete decision trail. Oracle-only columns are prefixed and never loaded by screen().
    pos = {int(n): i for i, n in enumerate(d.source_index)}
    kept = set(map(int, keep))
    picks = set(map(int, proposed))
    manifest = []
    for i, (r, t) in enumerate(zip(c.train, c.truth)):
        j = pos.get(i, -1)
        ok = j != -1
        status = (
            "missing"
            if not ok
            else "duplicate" if j not in kept else "quarantine" if d.suspect[j] else "keep"
        )
        row = dict(
            id=r.key,
            action=status,
            caption=tag(r.caption),
            visual=int(d.image[j].argmax()) if ok else -1,
            sound=int(d.sound[j].argmax()) if ok else -1,
            group=rows[d.group[j]].key if ok else "",
            cluster=int(d.cluster[j]) if ok else -1,
            priority=round(float(d.priority[j]), 6) if ok else 0.0,
            selected=int(j in picks),
            image_row=t.image_index,
            recording=t.voice_source,
            audit_truth=t.digit,
            audit_variant=t.variant,
            audit_group=t.group,
            audit_defect=t.defect,
        )
        manifest.append(row)
    file = out / f"fold{fold+1}.csv"
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    return dict(
        fold=fold + 1,
        heldout=c.held_out,
        anchors=len(c.anchor),
        train=len(c.train),
        eval=len(c.test),
        audit=audit,
        retrieval=query,
        duplicates=dup,
        outcomes=curves,
    )


def run(cache, out):
    data = Dataset(cache)
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        folds = [audit_fold(data, i, out) for i in range(3)]
    overall = {
        key: {arm: average([f["outcomes"][key][arm] for f in folds]) for arm in ARMS}
        for key in ["av", "audio"]
    }
    hits = sum(f["audit"]["hit"] for f in folds)
    nflags = sum(f["audit"]["flagged"] for f in folds)
    nbad = sum(f["audit"]["wrong"] for f in folds)
    total = {k: sum(f[k] for f in folds) for k in ["eval", "train"]}
    total.update(
        {
            k: sum(f["audit"][k] for f in folds)
            for k in [
                "complete",
                "missing",
                "unique",
                "filtered",
                "flagged",
                "hit",
                "wrong",
                "triage_found",
            ]
        }
    )
    total.update(
        dict(
            precision=hits / max(1, nflags),
            recall=hits / max(1, nbad),
            uniform_found=float(sum(np.mean(f["audit"]["uniform_found"]) for f in folds)),
            hit1=float(np.mean([f["retrieval"]["hit1"] for f in folds])),
            nmi=float(np.mean([f["audit"]["kmeans_nmi"] for f in folds])),
        )
    )
    t, p, a = [sum(f["duplicates"][k] for f in folds) for k in ("tp", "pred", "actual")]
    total["dedup"] = dict(tp=t, pred=p, actual=a, precision=t / max(p, 1), recall=t / max(a, 1))
    dump(
        out / "experiment.json",
        dict(
            source=source_manifest(),
            seed=SEED,
            note="Training windows overlap across folds. Totals describe processing events; test rows are disjoint.",
            class_support=TRAIN_COUNTS,
            budget=BUDGET,
            draws=DRAWS,
            arms=ARMS,
            folds=folds,
            aggregate=overall,
            totals=total,
        ),
    )
    print(total)
    for task, arms in overall.items():
        print(
            task,
            "macro F1, recall of 7/8/9",
            [(k, round(r["macro_f1"], 4), round(r["tail_recall"], 4)) for k, r in arms.items()],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    run(args.cache, args.out)
