"""Data access for the healthy 7T participant(s) in data/healthy_<initials>/.

native(s): whole-brain 7T MP2RAGE (0.69 x 0.69 x 0.8 mm, HD-BET skull-stripped) with FSL FIRST subcortical labels,
           JHU white-matter labels and FAST tissue classes, all reoriented to RAS so slicing is unambiguous.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'    # repo's data/ folder (gitignored)

FIRST = {10: 'L thalamus', 11: 'L caudate', 12: 'L putamen', 13: 'L pallidum', 16: 'Brainstem', 17: 'L hippocampus',
         18: 'L amygdala', 26: 'L accumbens', 49: 'R thalamus', 50: 'R caudate', 51: 'R putamen', 52: 'R pallidum',
         53: 'R hippocampus', 54: 'R amygdala', 58: 'R accumbens'}


@lru_cache(maxsize=1)   # whole-brain volumes are ~300 MB per participant
def native(s):
    d = DATA / f'healthy_{s}'

    def ras(name, dtype):
        img = nib.as_closest_canonical(nib.load(str(d / name)))
        return np.asarray(img.dataobj, dtype), img

    uni, img = ras('MP2RAGE_UNI_hdbet.nii.gz', np.float32)
    out = dict(uni=uni, first=ras('MP2RAGE_UNI_hdbet_first.nii.gz', np.int16)[0],
               fast=ras('MP2RAGE_UNI_hdbet_fast3_seg.nii.gz', np.int16)[0], spacing=img.header.get_zooms()[:3],
               folder=str(d))
    if (d / 'MP2RAGE_UNI_hdbet_WMrois.nii.gz').exists():
        out['jhu'] = ras('MP2RAGE_UNI_hdbet_WMrois.nii.gz', np.int16)[0]
    return out


# RAS volume -> 2D display slice, superior/anterior at the top
def axial(v, k):
    return np.rot90(v[:, :, k])


def coronal(v, j):
    return np.rot90(v[:, j, :])


def sagittal(v, i):
    return np.rot90(v[i, :, :])
