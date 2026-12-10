#!/usr/bin/env python3
# Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later
"""Usage: from leaf_io import read_dump; leaves = read_dump('run.bin')."""
import struct
import numpy as np
MAGIC = b"SAMLEAF1"

def read_dump(path):
    """Read little-endian SAMLEAF1 leaves in the solver output order."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:8] != MAGIC:
        raise ValueError("%s: not a SAMLEAF1 dump" % path)
    _version, n, mlev, _pad = struct.unpack_from("<iiii", raw, 8)
    lbox, t = struct.unpack_from("<dd", raw, 24)
    off = 40
    lev = np.frombuffer(raw, dtype="<i4", count=n, offset=off)
    off += 4 * n
    ii = np.frombuffer(raw, dtype="<i4", count=n, offset=off)
    off += 4 * n
    jj = np.frombuffer(raw, dtype="<i4", count=n, offset=off)
    off += 4 * n
    rho = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
    off += 8 * n
    prs = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
    return {"n": n, "mlev": mlev, "lbox": lbox, "t": t,
            "lev": lev, "i": ii, "j": jj, "rho": rho, "prs": prs}



def uv_path(path):
    """Velocity file <stem>.uv of a leaf file (also accepts the name <stem>.bin.uv)."""
    from pathlib import Path
    p = Path(path)
    current = p.with_suffix('.uv')
    return str(current if current.exists() else Path(str(p) + '.uv'))
