# coding=utf-8
"""Attribution package: compute_attr.

NOTE: this package must not be named `attr` — that is the import name of the
`attrs` library, a hard dependency of aiohttp (and therefore of vLLM).  With
the repo root on PYTHONPATH it shadowed site-packages/attr and any
`import attr` inside a third-party package detonated a circular import.
"""

from attribution.compute_attr import _build_batch

__all__ = [
    "_build_batch",
]
