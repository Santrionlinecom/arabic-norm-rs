# Skeleton benchmark

- 22,618 pages, 40.0 MB UTF-8; 8 rayon threads; Python 3.14.7; median of 3 runs
- 1-min load average 21.5 before, 21.8 after (shared server: treat numbers as rough)
- Python reference: `str.translate` (default mode) or a per-char loop (`keep_final_forms`, needs look-ahead)

| Mode | Python ref (s) | Rust per page (s) | Rust batch (s) | batch vs Python |
|---|---:|---:|---:|---:|
| default (position-free) | 2.481 | 0.593 | 0.379 | 6.5x |
| keep_final_forms=True | 21.075 | 0.594 | 0.454 | 46.4x |
