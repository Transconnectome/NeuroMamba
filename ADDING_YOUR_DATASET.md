# Adding Your Own Dataset

This document walks through the full protocol for using **NeuroMamba** on a new fMRI dataset — for either further pre-training or downstream evaluation. The pipeline below is the same one used in the [paper](paper/NeuroMamba_NeurIPS2025_BrainBodyFM.pdf) for UK Biobank, ABCD, and HCP.

---

## Table of Contents

1. [Overview](#overview)
2. [Step 1 — Standard preprocessing (HCP-style)](#step-1--standard-preprocessing-hcp-style)
3. [Step 2 — Compute per-run global statistics](#step-2--compute-per-run-global-statistics)
4. [Step 3 — Choose a scaling option](#step-3--choose-a-scaling-option)
5. [Step 4 — Convert to per-TR HDF5](#step-4--convert-to-per-tr-hdf5)
6. [Step 5 — Register the dataset with the data module](#step-5--register-the-dataset-with-the-data-module)
7. [Sanity checks](#sanity-checks)
8. [Common pitfalls](#common-pitfalls)

---

## Overview

NeuroMamba expects fMRI data **as a sequence of 96×96×96 per-TR volumes in HDF5 format**, packed one TR per `.pt` (or grouped per-subject HDF5 file). The crop/pad logic + adaptive background removal happens inside the model, so the only constraint at the data level is:

- **Spatial:** registered to MNI 2 mm space, cropped/padded to fit inside 96×96×96 with the brain centered.
- **Temporal:** at least `sequence_length=20` TRs per scan (paper default; can be longer if you intend variable-length input).
- **Intensity:** per-run global statistics applied; background voxels set to either 0 or per-run brain min (your choice — see [Step 3](#step-3--choose-a-scaling-option)).

End-to-end you'll go from `sub-XXX_task-rest_bold.nii.gz` → `sub-XXX/frame_0.pt … frame_T-1.pt` (or a single HDF5 file per subject), which the `fMRIDataModule` then loads through the dataset class you register in [Step 5](#step-5--register-the-dataset-with-the-data-module).

---

## Step 1 — Standard preprocessing (HCP-style)

Apply the same minimal-preprocessing pipeline used in the paper (Appendix A). If you already have HCP-style preprocessed data (e.g. from `fmriprep`), skip ahead.

**Required steps**:

1. Slice timing correction (optional but recommended for TR > 1s).
2. Motion correction.
3. Bias field correction (e.g. N4).
4. Skull stripping (e.g. BET, SynthStrip).
5. Co-registration of fMRI to the subject's T1.
6. Spatial normalization to **MNI 2 mm space** (output ≈ 91×109×91 voxels).
7. Optional: regression of nuisance covariates (motion, WM/CSF mean signals) — **the paper does not regress these out**, leaving them to the model.
8. Save as `.nii.gz` with the original 4D layout `(W, H, D, T)`.

Reference pipelines: HCP Minimal Preprocessing Pipelines, fMRIPrep, ABCD-BIDS pipeline. Any of these produces compatible output.

> 💡 If your raw data uses TRs ≠ HCP's 0.72 s, that is fine — NeuroMamba operates on patches with no fixed-TR assumption. Just keep TRs consistent **within a dataset**.

After this step, your data lives at, e.g., `/data/myproj/preproc/<subject>/sub-XXX_task-rest_bold.nii.gz`.

---

## Step 2 — Compute per-run global statistics

For each run (one 4D NIFTI file), compute the **mean and std of brain-only voxels** (i.e., voxels where the value is non-zero after skull stripping). These global stats are used to scale the entire run uniformly in Step 3 — preventing per-frame normalization from leaking temporal signal into the model.

The `preprocessing.py` script in this repo does this internally inside `read_data`:

```python
background = data == 0                              # non-brain mask
global_mean = data[~background].mean()
global_std  = data[~background].std()
```

If you want to inspect stats before scaling, run `preprocessing.py` with a small subset and log `global_mean` / `global_std` per subject. Outliers (very large std or very small mean) typically indicate motion-heavy runs you may want to exclude.

---

## Step 3 — Choose a scaling option

NeuroMamba supports **four scaling configurations**, defined by two binary choices in `project/module/utils/data_preprocess_and_load/preprocessing.py`:

| Option name | `scaling_method` | `fill_zeroback` | Brain values | Background values |
|:------------|:------:|:------:|:-----------|:-----------------|
| **`znorm_minback`** ⭐ *(paper default)* | `'z-norm'` | `False` | `(x − μ) / σ` | per-run **min** of z-scored brain |
| `znorm_zeroback` | `'z-norm'` | `True`  | `(x − μ) / σ` | **0** |
| `minmax_minback` | `'minmax'` | `False` | `(x − min) / (max − min)` ∈ [0, 1] | per-run **min** (= 0) |
| `minmax_zeroback` | `'minmax'` | `True`  | `(x − min) / (max − min)` ∈ [0, 1] | **0** (= min) |

**Recommendation for matching the paper**: use **`znorm_minback`** — i.e., `scaling_method='z-norm'` with `fill_zeroback=False`. This is the default in `preprocessing.py:main()`.

```python
# preprocessing.py:51
def main():
    dataset_name = 'YourDataset'
    load_root    = os.environ.get('NIFTI_INPUT_DIR', '/path/to/your/cleaned_nifti')
    save_root    = os.environ.get('HDF5_OUTPUT_DIR', f'/path/to/{dataset_name}_MNI_to_TRs_minmax')
    scaling_method = 'z-norm'   # ← paper default
    # fill_zeroback defaults to False in read_data() → minback
```

### Why minback instead of zeroback?

After skull stripping, the **brain region's minimum z-score is typically around -2 to -3**. Setting the background to this min (rather than 0) keeps the background "outside" the brain's value distribution, which makes the adaptive background-removal head (`calc_loss_without_background`) cleaner: the model's positional encoding still discriminates non-brain voxels, but their intensity is unambiguously *below* every brain voxel.

If you set background to 0 (`fill_zeroback=True`), some brain voxels with negative z-scores will fall *below* the background value, blurring the boundary. For most downstream tasks the difference is small, but the paper used `minback` for consistency with the background-removal ablation in Table 1.

---

## Step 4 — Convert to per-TR HDF5

`preprocessing.py` saves each TR as a separate `.pt` file under `<save_root>/<subject>/frame_<i>.pt`:

```bash
# Set CPU cores (>32 recommended for parallel preprocessing)
export NIFTI_INPUT_DIR=/data/myproj/preproc          # directory of *.nii.gz
export HDF5_OUTPUT_DIR=/data/myproj/hdf5_minback     # output destination

python project/module/utils/data_preprocess_and_load/preprocessing.py
```

This will create `<HDF5_OUTPUT_DIR>/img/<subject>/frame_*.pt` and an empty `<HDF5_OUTPUT_DIR>/metadata/` folder. Place your participants TSV / labels CSV in `<HDF5_OUTPUT_DIR>/metadata/`.

### Alternative: Single HDF5 per subject

For faster I/O on parallel file systems (Lustre, GPFS, DAOS), use `convert_data_into_hdf5_revised.py` which produces one HDF5 file per subject containing all TRs as a single dataset. This is the format used in the paper for Aurora/NERSC training.

```bash
python project/module/utils/data_preprocess_and_load/convert_data_into_hdf5_revised.py \
    --nifti_root /data/myproj/preproc \
    --output_root /data/myproj/hdf5 \
    --scaling_method z-norm \
    --fill_zeroback 0
```

Use `convert_data_into_hdf5_revised_nogzip.py` for uncompressed (faster) HDF5 — recommended if you have storage to spare.

Final layout:

```
<HDF5_OUTPUT_DIR>/
├── img/
│   ├── sub-001/
│   │   ├── frame_0.pt
│   │   ├── frame_1.pt
│   │   └── ...
│   ├── sub-002/
│   └── ...
└── metadata/
    └── participants.tsv      # subject_id, sex, age, ... — your labels
```

---

## Step 5 — Register the dataset with the data module

Open `project/module/utils/data_module.py` and find the `_get_dataset_class` (or equivalent) method. Add a branch for your dataset:

```python
elif dataset_name == 'YourDataset':
    return YourDatasetClass
```

Then in `project/module/utils/data_preprocess_and_load/datasets_hdf5.py`, add a class that subclasses `BaseDatasetHDF5`:

```python
class YourDataset(BaseDatasetHDF5):
    """
    YourDataset (per-subject HDF5 layout under <image_path>/img/<subject>/).
    Labels file: <image_path>/metadata/participants.tsv with columns
        subject_id, sex (M/F), age (years), ...
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _build_data_index(self):
        # 1. read participants.tsv
        # 2. for each subject, list frames in img/<subject>/
        # 3. return list of (subject_id, label, frame_paths)
        ...
```

Use the existing dataset classes (`S1200`, `ABCD`, `UKB`, `HCP`) in `datasets_hdf5.py` as a reference. For a per-subject HDF5 layout, only `_build_data_index` typically needs to be implemented.

Finally, you can train:

```bash
python project/main.py \
    --model fmamba \
    --dataset_name YourDataset \
    --image_path /data/myproj/hdf5_minback \
    --downstream_task sex \
    --downstream_task_type classification \
    --load_model_path /path/to/3M_E192.pt \
    --embed_dim 192 --depth 12 \
    --patch_size 6 6 6 2 \
    --img_size 96 96 96 20 \
    --batch_size 2 \
    --precision bf16 \
    --max_epochs 30 \
    --strategy deepspeed_stage_1 \
    --loggername wandb
```

---

## Sanity checks

Before kicking off a multi-node training run, verify your preprocessing is correct:

1. **Visual check** — open `<HDF5_OUTPUT_DIR>/img/sub-XXX/frame_0.pt` in your favorite viewer and confirm:
   - The brain is **centered** in a 96×96×96 volume.
   - There is **no obvious cropping into brain tissue**.
   - Background is uniform (= 0 for `zeroback`, ≈ −2 to −3 for `znorm_minback`).
2. **Dummy run** — train for 1 epoch on the `Dummy` dataset to confirm your config loads correctly:
   ```bash
   python project/main.py --model fmamba --dataset_name Dummy --downstream_task sex \
       --downstream_task_type classification --limit_batches --max_epochs 1
   ```
3. **Single-batch overfit** — train on `--limit_batches` (4 batches) for a few epochs; loss should drop to near zero. If not, your data loading is wrong.
4. **Background fraction** — log the fraction of non-brain tokens reported during training. The paper reports ~60% background tokens; if yours is dramatically different, the crop/pad in Step 1 may be off-center.

---

## Common pitfalls

| Symptom | Likely cause | Fix |
|:--------|:-------------|:----|
| `IndexError` during patch embedding | input not exactly 96×96×96 | inspect your crop/pad in Step 1 |
| Loss stuck at the per-TR variance | scaling not applied; data range is full 16-bit | verify `scaling_method` is set in `preprocessing.py` and re-run |
| OOM at micro batch 1 | embed_dim too large, or `sequence_length > 20` | drop to embed_dim=192, sequence_length=20 |
| Background tokens > 80% | brain not centered, or skull-strip left a big margin | re-run BET / re-crop |
| All subjects same prediction | label leakage in `_build_data_index` — duplicate IDs across splits | check 80/10/10 split is by subject, not by frame |
| `mamba_ssm.ops.triton.*` import error | `causal-conv1d` not installed, or CUDA version mismatch | reinstall with matching CUDA: `pip install causal-conv1d==<ver> --no-build-isolation` |
| `RuntimeError: weights_only=True` on `torch.load` | newer PyTorch requires explicit opt-out | use `torch.load(..., weights_only=False)` |

---

If you run into anything not covered here, please open a [GitHub Issue](https://github.com/Transconnectome/NeuroMamba/issues) with your dataset description, preprocessing command, and the failing log.
