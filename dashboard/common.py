"""Shared helpers for the dashboard builders (22 Nov 2026), after Hydrogen_Storage_TM_Mg/docs/HOW_TO_DEPLOY_DASHBOARD.md.

Each page = one self-contained HTML file: template <page>_page.html with placeholders <!--CSS-->, <!--DATA-->, <!--COMMON-->;
meta JSON goes to <script id="meta-json">, packed arrays to <script id="data-NAME"> (base64(gzip(bytes))).
"""
import base64
import datetime
import gzip
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "site" / "public"
LIMIT = 25 * 1024 * 1024          # Cloudflare asset limit per file


def pack(arr, dtype):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(arr).astype(dtype).tobytes(), 9)).decode()


def clean(x):
    """NaN/inf -> None, numpy -> python, recursively (JSON.parse must not see NaN)."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def build(template, out_name, meta, blobs=None):
    meta = dict(meta, built=datetime.date.today().isoformat())
    page = (HERE / template).read_text(encoding="utf-8")
    js = json.dumps(clean(meta), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    data = f'<script type="application/json" id="meta-json">{js}</script>\n'
    data += "\n".join(f'<script type="text/plain" id="data-{k}">{v}</script>' for k, v in (blobs or {}).items())
    page = page.replace("<!--CSS-->", "<style>\n" + (HERE / "common.css").read_text(encoding="utf-8") + "</style>")
    page = page.replace("<!--DATA-->", data)
    page = page.replace("<!--COMMON-->", "<script>\n" + (HERE / "common.js").read_text(encoding="utf-8") + "</script>")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / out_name
    path.write_text(page, encoding="utf-8")
    size = path.stat().st_size
    assert size <= LIMIT, f"{path} is {size / 1e6:.1f} MB > 25 MiB"
    print(f"wrote {path} ({size / 1e6:.2f} MB)")


def read_extxyz_frames(fn, which=None):
    """Light extxyz reader for these files: yields (species, pos (n,3), extra cols (n,k), cell diag (3,), header) per frame.
    which: None = all frames, 'last' = last frame only."""
    import re
    lines = open(fn).read().splitlines()
    starts, i = [], 0
    while i < len(lines):
        n = int(lines[i]); starts.append((i, n)); i += n + 2
    sel = starts[-1:] if which == "last" else starts
    for i, n in sel:
        h = lines[i + 1]
        cell = np.array(re.search(r'Lattice="([^"]+)"', h).group(1).split(), float).reshape(3, 3)
        rows = [l.split() for l in lines[i + 2:i + 2 + n]]
        sp = np.array([r[0] for r in rows])
        a = np.array([r[1:] for r in rows], float)
        yield sp, a[:, :3], a[:, 3:], np.diag(cell).copy(), h
