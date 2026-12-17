"""Recover the exact 100 benchmark MP4s from an offline report, without executing HTML."""

import argparse
import base64
import json
from pathlib import Path

from .sources import sha

MARKER = '<script type="application/json" id="payload">'
PREFIX = "data:video/mp4;base64,"


def extract(html: Path, trace: Path, dest: Path) -> int:
    """Validate every asset against video.json before writing any files."""
    page = html.read_text(encoding="utf-8")
    _, found, tail = page.partition(MARKER)
    payload, end, _ = tail.partition("</script>")
    if not found or not end:
        raise ValueError("expected an embedded ClipAudit payload")
    rows = json.loads(trace.read_text(encoding="utf-8"))["rows"]
    expected = {r["row"]: (r["sha256"], r["bytes"]) for r in rows}
    if not expected or len(rows) != len(expected):
        raise ValueError("invalid video manifest")
    content = {}
    for film in json.loads(payload)["films"]:
        idx = film["row"]
        if type(idx) is not int or idx < 0 or idx not in expected or idx in content:
            raise ValueError("invalid or duplicate row")
        uri = film["clip"]
        if not isinstance(uri, str) or not uri.startswith(PREFIX):
            raise ValueError("not an embedded MP4")
        data = base64.b64decode(uri[len(PREFIX) :], validate=True)
        if (sha(data), len(data)) != expected[idx]:
            raise ValueError(f"video mismatch at row {idx}")
        content[idx] = data
    if content.keys() != expected.keys():
        raise ValueError("incomplete film set")
    dest.mkdir(parents=True, exist_ok=True)
    for idx, data in content.items():
        path = dest / f"{idx}.mp4"
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise FileExistsError(f"refusing to replace {path}")
    for idx, data in content.items():
        path = dest / f"{idx}.mp4"
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
    return len(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=Path("ClipAudit.html"))
    p.add_argument("--trace", type=Path, default=Path("results/video.json"))
    p.add_argument("--out", type=Path, default=Path("media"))
    args = p.parse_args()
    print("Verified MP4s:", extract(args.html, args.trace, args.out))
