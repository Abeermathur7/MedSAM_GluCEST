# MedSAM on 7T brain MRI: anatomy, tumour, CEST and GluCEST

Course project (BIA). Tool: MedSAM (Ma et al., Nat. Commun. 15, 654, 2024; github.com/bowang-lab/MedSAM), the Segment
Anything Model fine-tuned on 1.57 M medical image–mask pairs. Draw a box, get the structure.

Everything is in one notebook, `notebooks/MedSAM_combined.ipynb`:

| Part | Data | Target |
|---|---|---|
| 1 | 7T MP2RAGE, healthy participant | subcortical structures, corpus callosum (vs FSL FIRST / JHU atlas) |
| 2 | post-Gd T1 MPRAGE, tumour patient | tumour in 2D and 3D, MedSAM vs SAM, box sensitivity |
| 3 | CEST (S0, APT) of the same tumour | tumour, MedSAM vs SAM |
| 4 | 7T GluCEST, MS subject 46 | MS lesion, MedSAM vs SAM, GluCEST in lesion vs NAWM |

`medsam_glucest/` holds the helpers part 1 uses: the MedSAM wrapper (`model.py`), the MP2RAGE loader (`data.py`),
metrics (`metrics.py`) and the structure evaluation (`experiments.py`). Results the notebook writes go to
`outputs/combined/` (gitignored).

## Setup

```bash
python -m venv medsam && medsam\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ipykernel install --user --name medsam
```

Part 4 also needs the original `segment_anything` package (pip install it, or
`pip install -e` the MedSAM repo); the MedSAM and SAM Hugging Face weights download on first use. A GPU is not needed.

## Data

The data is not included in this repository: it is human research data. To run the notebook you need your
own approved access to it; place the files in `data/` (gitignored, never commit or upload it) like this:

| Folder | Contents | Used in |
|---|---|---|
| `data/healthy_JX/` | MP2RAGE UNI (HD-BET), FSL FIRST, FAST, JHU WM labels | part 1 |
| `data/tumor/` | post-Gd T1 DICOM series, post-Gd CEST `.mat`, manual tumour masks (T1 and CEST grid) | parts 2–3 |
| `data/ms_sub46/` | raw GluCEST `.mat`, MP2RAGE UNI and saturation DICOM series, manual lesion, MedSAM GUI masks, SAM box | part 4 |
| `data/models/` | original SAM ViT-B checkpoint (`sam_vit_b_01ec64.pth`) | part 4 |

## Notes

* Pre-processing: MedSAM's own recipe (percentile window, [0, 1], 1024²), with each slice zero-padded to a square
  first; the Hugging Face defaults and a straight resize both lose accuracy on non-square MRI slices (part 1.6).
* Reference masks are not ground truth: FSL FIRST is a shape model and the JHU atlas a warped template.
* Data sharing: the images are human research data. Check with the PI / IRB before uploading images or the notebook
  with its figures anywhere public.
