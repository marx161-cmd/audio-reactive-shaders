#!/usr/bin/env python3
"""The grid that SHIPS (2026-11-18, operator's ears on the before/after click renders: "after wins" on tricot
タラッタラッタ, Pink Floyd Money, tricot 爆裂パニエさん): grid.py's beats + bars, and for songs that repeat at a bar length
other than 2 / 4 / 8 (grid_bars.py's song gate) the bars from the repetition-aware bar step (grid_bars round 4:
+3 points bar-length match on odd-meter charts, plain charts and Beatles bit-identical). Every other song gets exactly
grid.compute's output. grid.py's CLI writes THIS into grid.npz; `grid.compute` stays the base for the eval scripts.
Check: `control.py --grid-module grid_final`."""
import numpy as np
import grid as G
import grid_bars as GB

VER = G.VER      # same file version: only gated songs change, they are re-run by id (see REWORK_TODO 2026-11-18)


def _consistency(g):
    """share of bars that have the song's most common bar length"""
    bl = np.asarray(g["bar_len"]).astype(int)
    return 0.0 if bl.size == 0 else float(np.bincount(bl).max()) / bl.size


def compute(i):
    g = G.compute(i)
    if isinstance(g, str):
        return g
    try:
        b = GB.compute(i)
    except Exception:
        b = "error"
    if isinstance(b, str) or np.array_equal(np.asarray(b["downbeats"]), np.asarray(g["downbeats"])):
        # NOTE 2026-11-18: a "only where the bars get more consistent" rule (_consistency) was tried and REJECTED: it
        # dropped tricot タラッタラッタ (4 -> 7) and Pink Floyd Money, the songs the operator's ears approved, and kept
        # Meshuggah Pravus. The gate inside grid_bars (REP_SONG_GATE) is the only condition.
        g = dict(g); g["bars_step"] = np.array("base")
        return g
    b = dict(b); b["bars_step"] = np.array("repetition")
    return b
