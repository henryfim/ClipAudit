"""Pure curation policy. This module sees observations and the reference bank only.

No source identifiers, labels from an audit, injected flags, or test rows are
accepted by the screening function. Labels are available only for the bank.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from .corpus import Record, digest, material, tag


def unit(x, axis=-1):
    return x / np.maximum(1.0e-8, np.linalg.norm(x, axis=axis, keepdims=True))


def fingerprint(frame):
    # Four independent byte lookups from 32 low-frequency DCT coefficients.
    f = dctn(frame.astype("f4"), norm="ortho")[:6, :6].ravel()[1:33]
    return np.packbits(f > 0).tolist()


class Groups:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while i != self.p[i]:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def neighbors(rows):
    """Hash exact copies; only verify nearby DCT buckets for visual + acoustic matches."""
    n = len(rows)
    ds = Groups(n)
    buckets = defaultdict(list)
    keys = {}
    pairs = set()
    exact = set()
    near = set()
    for i, x in enumerate(rows):
        h = digest(x)
        if h in keys:
            ds.union(i, keys[h])
            exact.add((keys[h], i))
            continue
        keys[h] = i
        for band, word in enumerate(fingerprint(x.frame)):
            bucket = buckets[(band, word)]
            pairs.update((j, i) for j in bucket)
            bucket.append(i)
    image = unit(np.stack([x.frame.ravel() for x in rows]).astype("f4"))
    sound = unit(np.stack([x.mfcc for x in rows]))
    for a, b in sorted(pairs):
        # Spectral verification plus visual check. Unaligned time edits need stronger fingerprints.
        if image[a] @ image[b] >= 0.985 and sound[a] @ sound[b] >= 0.995:
            ds.union(a, b)
            near.add((a, b))
    group = np.array([ds.find(i) for i in range(n)])
    return group, dict(
        exact=len(exact),
        near=len(near),
        pairs=len(pairs),
        all_pairs=n * (n - 1) // 2,
        edges=sorted(exact | near),
    )


def stack(rows):
    return np.stack([r.frame.ravel() for r in rows]).astype("f8"), np.stack(
        [r.mfcc for r in rows]
    ).astype("f8")


def linear():
    return LogisticRegression(C=0.18, solver="lbfgs", max_iter=500, tol=1.0e-5)


class Embedder:
    """Two small supervised encoders fitted only on a 320-example reference set."""

    def __init__(self, anchors, y):
        a, b = stack(anchors)
        self.v = StandardScaler().fit(a)
        self.a = StandardScaler().fit(b)
        v, a = self.transform(anchors)
        self.vm = linear().fit(v, y)
        self.am = linear().fit(a, y)

    def transform(self, x):
        v, a = stack(x)
        return np.clip(self.v.transform(v), -4, 4), np.clip(self.a.transform(a), -4, 4)

    def encode(self, x):
        v, a = self.transform(x)
        return self.vm.predict_proba(v), self.am.predict_proba(a)


@dataclass
class Decision:
    source_index: np.ndarray
    captions: np.ndarray
    group: np.ndarray
    keep: np.ndarray
    candidate_stats: dict
    image: np.ndarray
    sound: np.ndarray
    suspect: np.ndarray
    priority: np.ndarray
    cluster: np.ndarray


def screen(raw: list[Record], encoder: Embedder):
    valid = np.array([i for i, r in enumerate(raw) if material(r)])
    rows = [raw[i] for i in valid]
    text = np.array([tag(r.caption) for r in rows])
    group, report = neighbors(rows)
    pv, pa = encoder.encode(rows)
    # Keep the representative with strongest cross-modal support, ID breaks a tie.
    q = (pv + pa) * 0.5
    agreement = q[np.arange(len(rows)), text]
    best = {}
    for i, g in enumerate(group):
        if g not in best or agreement[i] > agreement[best[g]]:
            best[g] = i
    keep = np.array(sorted(best.values()))
    guess = pv.argmax(1)
    disagree = (guess != text) & (guess == pa.argmax(1))
    suspect = disagree & (pv.max(1) >= 0.55) & (pa.max(1) >= 0.40)
    score = (1 - agreement) * (0.5 + 0.5 * disagree) * np.sqrt(pv.max(1) * pa.max(1))
    # These clusters are for drift / impurity inspection, not target labels.
    z = normalize(np.column_stack([pv, pa]))
    km = KMeans(n_clusters=10, n_init=8, random_state=19).fit(z[keep])
    return Decision(valid, text, group, keep, report, pv, pa, suspect, score, km.predict(z))


def corrected_indices(d: Decision, n: int):
    return d.keep[np.argsort(-d.priority[d.keep], kind="stable")[:n]]


def cross_retrieval(encoder, heldout, labels):
    """Rank all held-out utterances per visual query, excluding the synthetic partner.

    Relevance is class equality, not instance identity. Target 49 of 499 items.
    """
    pv, pa = encoder.encode(heldout)
    sims = unit(pv) @ unit(pa).T
    np.fill_diagonal(sims, -np.inf)
    ix = np.argsort(-sims, axis=1, kind="stable")[:, :5]
    rel = labels[ix] == labels[:, None]
    return dict(
        hit1=float(rel[:, 0].mean()),
        hit5=float(rel.any(1).mean()),
        precision5=float(rel.mean()),
        candidate_count=len(heldout) - 1,
        relevant_per_class=int((labels == 0).sum() - 1),
    )


def sample_plan(labels, power=0.5):
    counts = np.bincount(labels, minlength=10)
    if not counts.all():
        raise ValueError("cannot reweight a missing class")
    w = counts[labels].astype(float) ** (-power)
    # Preserve the loss scale as well as the sample budget.
    w /= w.mean()
    return w, np.bincount(labels, weights=w, minlength=10) / w.sum()
