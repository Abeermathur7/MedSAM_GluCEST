"""Box-prompted MedSAM on FSL FIRST subcortical structures (used in part 1.6 of the combined notebook)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as DT
from .metrics import box_from_mask, dice, hd95, largest_component

DEFAULT_STRUCTS = [10, 49, 11, 50, 12, 51, 17, 53]        # L/R thalamus, caudate, putamen, hippocampus


def best_axial_slice(mask3d):
    return int(np.argmax(mask3d.sum(axis=(0, 1))))


def structure_eval(model, s, labels=DEFAULT_STRUCTS, offsets=(0,)):
    """One row per (structure, slice): the slice of largest area plus optional offsets (in slices)."""
    nv = DT.native(s)
    sp = (nv['spacing'][1], nv['spacing'][0])                  # display rows = A, cols = R
    rows = []
    for lab in labels:
        m3 = nv['first'] == lab
        if not m3.any():
            continue
        k0 = best_axial_slice(m3)
        for off in offsets:
            k = k0 + off
            ref = largest_component(DT.axial(m3, k))
            box = box_from_mask(ref, pad=2)
            if box is None:
                continue
            pred = model.segment(DT.axial(nv['uni'], k), box)[0]
            rows.append(dict(Subject=s, structure=DT.FIRST[lab], label=lab, slice=k, offset=off,
                             dice=dice(pred, ref), hd95_mm=hd95(pred, ref, sp),
                             area_ref_mm2=ref.sum() * sp[0] * sp[1], area_pred_mm2=pred.sum() * sp[0] * sp[1]))
    return pd.DataFrame(rows)
