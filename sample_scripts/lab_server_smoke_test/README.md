# Lab-Server Smoke Tests (A5000 / A6000 / RTX)

Two SLURM scripts that exercise the **full workflow** on a single NVIDIA GPU (Ampere or newer, ≥24 GB VRAM). Their only purpose is to verify that the venv + data + model + training loop work end-to-end before launching a multi-node run on the cluster.

| Script | Duration | Purpose |
|:-------|:---------|:--------|
| [`slurm_a5000_dummy_smoke.sh`](slurm_a5000_dummy_smoke.sh) | ~10 min | Dummy data, no checkpoint — confirms install + import + 1-GPU training loop. |
| [`slurm_a5000_hcp_finetune_smoke.sh`](slurm_a5000_hcp_finetune_smoke.sh) | ~1–2 h | Real HCP data + downloaded 3M_E192.pt checkpoint — 5-epoch fine-tune. Confirms data loading + checkpoint loading + bf16 training on the lab server. |

---

## Quickstart

```bash
# 0. Clone + venv
git clone https://github.com/Transconnectome/NeuroMamba.git
cd NeuroMamba
export NEUROMAMBA_VENV_PATH=$HOME/neuromamba_env
bash setup_env.sh                                    # ~15 min, one-time

# 1. Set required env vars
export PROJECT_ROOT=$PWD
export HCP_HDF5_PATH=/path/to/hcp_hdf5               # only for the HCP fine-tune test

# 2. Smoke test #1 — dummy data
sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_dummy_smoke.sh
# → check logs/smoke_neuromamba_smoke-<JOBID>.out
# → TensorBoard logs land in output/neuromamba-smoke/

# 3. Download pretrained checkpoint (only for HCP test)
mkdir -p checkpoints
wget https://github.com/Transconnectome/NeuroMamba/releases/download/v1.0.0/3M_E192.pt \
     -O checkpoints/3M_E192.pt

# 4. Smoke test #2 — HCP fine-tune
sbatch sample_scripts/lab_server_smoke_test/slurm_a5000_hcp_finetune_smoke.sh
# → check logs/ft_smoke_neuromamba_ft_smoke-<JOBID>.out

# 5. View TensorBoard
tensorboard --logdir output --port 6006
# (open http://<lab-server>:6006 — use SSH tunnel if needed)
```

Both smoke tests use `--loggername tensorboard` so no third-party login is needed. To switch to W&B for real runs, change `--loggername tensorboard` → `--loggername wandb` and run `wandb login` once.

---

## What "success" looks like

### Test #1 — dummy smoke

The job should produce a `.out` log that contains:

```
[INFO] === GPU ===
NVIDIA-SMI ... A5000 (or A6000 / RTX)
[INFO] === Python + Torch + Mamba check ===
  torch: 2.x.x | cuda: True | bf16: True
  device: NVIDIA RTX A5000
  mamba-ssm: OK
  FMamba import: OK
[INFO] === Starting 2-epoch dummy smoke training ===
... pytorch_lightning epoch progress bars ...
... 2 epochs complete, no crash ...
[INFO] === Smoke test finished ===
```

If the run exits cleanly, the install is correct. The numerical results are meaningless (the data is random).

### Test #2 — HCP fine-tune smoke

After 5 epochs the TensorBoard run (`output/neuromamba-ft-smoke/`) should show:

- **Training loss** decreasing
- **`valid_acc`** rising above 0.5 (chance) and trending upward
- No CUDA OOM, no NaN

```bash
tensorboard --logdir output/neuromamba-ft-smoke --port 6006
```

For the actual paper number (94.86% test acc at 30 epochs), use the multi-node PBS scripts in `sample_scripts/downstream/HCP/`.

---

## Troubleshooting

| Symptom | Cause | Fix |
|:--------|:------|:----|
| `ImportError: causal-conv1d` | binary built against wrong CUDA | `pip install causal-conv1d --no-build-isolation` with matching CUDA |
| `bf16 not supported` | pre-Ampere GPU (V100, P100) | drop to `--precision 16` (fp16) |
| OOM at `batch_size=1` | sequence too long or embed too big | drop `sequence_length` to 16 or `embed_dim` to 128 |
| `FileNotFoundError: HCP_HDF5_PATH` | data not preprocessed | follow `ADDING_YOUR_DATASET.md` |
| Hangs at "Initializing distributed" | DeepSpeed mis-detecting nodes | for single GPU use `--strategy ddp` instead of `deepspeed_stage_1` |
| TensorBoard logs missing | `output/` dir not writable | `chmod u+w output/` or set `--default_root_dir <writable path>` |

---

## Why two scripts?

The dummy test isolates **install issues** (mamba-ssm compile, CUDA mismatch, missing deps) without needing any data — it's the fastest path to "venv is good." The HCP fine-tune test isolates **data + checkpoint loading** issues — useful before scaling up.

After both pass, you can confidently launch a full reproduction run by adapting one of the PBS scripts in `sample_scripts/downstream/HCP/`.
