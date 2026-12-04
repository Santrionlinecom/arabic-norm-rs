"""Benchmark: rasm skeleton, pure Python reference vs Rust (single / rayon batch).

Run:  uv run python bench/make_sample.py && uv run python bench/bench_skeleton.py
Writes bench/results_skeleton.md. Uses the same sample as bench/bench.py.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import arabic_norm as rs
from arabic_norm import reference as py

HERE = Path(__file__).parent
DATA = HERE / "data" / "sample.jsonl"
REPEAT = int(os.environ.get("BENCH_REPEAT", "5"))


def timeit(fn: Callable[[], object]) -> float:
    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> None:
    load_before = os.getloadavg()[0]
    texts = [json.loads(line)["text"] for line in DATA.open(encoding="utf-8")]
    mb = sum(len(t.encode()) for t in texts) / 2**20

    rows = []
    for label, mode in [
        ("default (position-free)", {}),
        ("keep_final_forms=True", {"keep_final_forms": True}),
    ]:
        # Correctness gate before timing.
        expected = py.skeleton_batch(texts, **mode)
        assert rs.skeleton_batch(texts, **mode) == expected
        assert [rs.skeleton(t, **mode) for t in texts] == expected
        t_py = timeit(lambda m=mode: [py.skeleton(t, **m) for t in texts])
        t_one = timeit(lambda m=mode: [rs.skeleton(t, **m) for t in texts])
        t_batch = timeit(lambda m=mode: rs.skeleton_batch(texts, **m))
        rows.append((label, t_py, t_one, t_batch))

    lines = [
        "# Skeleton benchmark",
        "",
        f"- {len(texts):,} pages, {mb:.1f} MB UTF-8; {rs.num_threads()} rayon threads; "
        f"Python {platform.python_version()}; median of {REPEAT} runs",
        f"- 1-min load average {load_before:.1f} before, {os.getloadavg()[0]:.1f} after "
        "(shared server: treat numbers as rough)",
        "- Python reference: `str.translate` (default mode) or a per-char loop "
        "(`keep_final_forms`, needs look-ahead)",
        "",
        "| Mode | Python ref (s) | Rust per page (s) | Rust batch (s) | batch vs Python |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {label} | {a:.3f} | {b:.3f} | {c:.3f} | {a / c:.1f}x |" for label, a, b, c in rows
    ]
    out = "\n".join(lines) + "\n"
    (HERE / "results_skeleton.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
