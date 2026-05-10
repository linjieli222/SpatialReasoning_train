# Mixed-Ratio Ablation: VCoT:AO at 1:2 and 2:1 (td_ego_dir)

**Date**: 2026-05-10
**Owner**: linjli
**Goal**: Add ablation rows to the paper's Mixed Training analysis showing how the VCoT:AO ratio affects downstream PT/PET accuracy.

## Background

The paper's main result row "+ Mixed Training" combines IPT (visual-CoT, called VCoT in the codebase) and label-only (answer-only, "AO") data at a **1:1 ratio**. The Mixed Training row outperforms the IPT-only and label-only-only rows on synthetic and real PT, motivating the question: *is 1:1 actually optimal, or would shifting toward more AO (or more VCoT) further improve the model?*

This experiment adds two ablations:
- **1:2** — 1 VCoT : 2 AO (more answer-only)
- **2:1** — 2 VCoT : 1 AO (more visual-CoT/IPT)

## Identifying the paper's baseline run

Three candidate runs already exist in `/gpfs/scrubbed/krishna/linjli/bagel_debug_output/`:
- `tifa_v3_td_ego_dir_mixed/mixed_vcot_ao_td_ego_dir_8gpu/` (from BAGEL base, 10k steps)
- `tifa_v3_td_ego_dir_mixed_from_vcot/mixed_from_vcot_s7k_td_ego_dir_8gpu/` (resumes VCoT-l32 step 7k, 5k mixed steps)
- `tifa_v3_td_ego_dir_mixed_from_vcot/mixed_from_vcot_s2k_td_ego_dir_8gpu/` (resumes VCoT-l32 step 2k, 5k mixed steps)

Paper supplementary `tab:pt_breakdown` "Mixed Training" row reports per-split accuracy (max over `bagel_mot_nothink` and `bagel_mot_answeronly` per the caption):

> EgoDir 71.7 / Path 65.1 / PathArr 63.2 / Real 50.6 / Real+Arr 66.5

Cross-checking eval results across the three candidate runs:

| Run / step | EgoDir | Path | PathArr | Real_path | Real_arr |
|---|---|---|---|---|---|
| Paper "+ Mixed Training" | **71.7** | **65.1** | **63.2** | **50.6** | **66.5** |
| `mixed_vcot_ao` step 8000 (nothink) | 72.57 | 65.68 | 64.33 | 45.98 | 58.86 |
| `mfv7k` step 3000 (nothink) | 71.68 | 64.50 | 61.40 | — | — |
| **`mfv2k` step 3000–4000 (max(nothink, AO))** | **71.68 (s3k)** | 64.50 (s4k) | **63.16 (s3k AO)** | **50.57 (s4k)** | **66.45 (s4k)** |

The `mixed_from_vcot_s2k` run matches paper numbers most closely on the per-split breakdown (4 of 5 metrics within ±0.5 absolute), so the ablations mirror its setup exactly:
- **Resume from**: `tifa_v3_td_ego_dir_vcot_l32/vcot_td_ego_dir_8gpu/0002000_full_ema/`
- **Total steps**: 5,000
- **Save every**: 1,000 steps
- **Loss weights**: `mse_weight=1`, `ce_weight=1`, EMA `0.999`
- **Latent**: `max_latent_size=32` (512×512 outputs for ego)

## Ablation design

| Run | VCoT samples | AO samples | Ratio (VCoT:AO) | Total |
|---|---|---|---|---|
| Baseline (existing `mfv2k`) | 11,204 | 11,204 | 1:1 | 22,408 |
| **`mfv2k_v1to2`** (more AO) | 5,602 | 11,204 | 1:2 | 16,806 |
| **`mfv2k_v2to1`** (more VCoT) | 11,204 | 5,602 | 2:1 | 16,806 |

**Sample count rule**: cap at the dataset's natural max (11,204 each) — no upsampling, no oversampling. Ablation runs see 25% less data per epoch than baseline; we control for compute by holding step count constant at 5,000.

## File map

### New configs
- `data/configs/tifa_v3_td_ego_dir_mixed_vcot_ao_v1to2.yaml` — `num_used_data: [5602, 11204]`
- `data/configs/tifa_v3_td_ego_dir_mixed_vcot_ao_v2to1.yaml` — `num_used_data: [11204, 5602]`

### New training launchers
- `scripts/train_tifa_v3_td_ego_dir_mixed_v1to2_from_vcot_s2k.sh`
- `scripts/train_tifa_v3_td_ego_dir_mixed_v2to1_from_vcot_s2k.sh`

### Output directories (collision-free)
- 1:2 → `/gpfs/scrubbed/krishna/linjli/bagel_debug_output/tifa_v3_td_ego_dir_mixed_from_vcot_v1to2/mixed_v1to2_from_vcot_s2k_td_ego_dir_8gpu/`
- 2:1 → `/gpfs/scrubbed/krishna/linjli/bagel_debug_output/tifa_v3_td_ego_dir_mixed_from_vcot_v2to1/mixed_v2to1_from_vcot_s2k_td_ego_dir_8gpu/`

### Modified
- `scripts/watch_and_eval_mixed_from_vcot.sh` — added `mfv2k_v1to2` and `mfv2k_v2to1` `process_run` calls. The login01 cron (`*/2 * * * *`) auto-fires conversion + 5 nothink + 5 answeronly evals per checkpoint.

## Pre-flight

The VCoT-s2k starting checkpoint at `tifa_v3_td_ego_dir_vcot_l32/vcot_td_ego_dir_8gpu/0002000_full_ema/` was scrubbed locally (60-day auto-purge); only the `eval/` subdir survived. Source EMA weights (~55 GB) confirmed in Azure backup and restored via SLURM job.

Eval-log files (csv/xlsx/pkl) for prior baselines were also pruned and restored from Azure to enable head-to-head comparison.

## Submission

```
sbatch --job-name=mixed_v1to2 --time=24:00:00 \
  scripts/slurm/train_tifa_v3.slurm scripts/train_tifa_v3_td_ego_dir_mixed_v1to2_from_vcot_s2k.sh

sbatch --job-name=mixed_v2to1 --time=24:00:00 \
  scripts/slurm/train_tifa_v3.slurm scripts/train_tifa_v3_td_ego_dir_mixed_v2to1_from_vcot_s2k.sh
```

Both runs are tracked in `trainlog`.

## Wall-time estimate

Baseline `mfv2k` completed 5k steps in ~13.4h on 8×H200 (≈ 9.6 sec/step). Ablation runs use 25% less data per epoch but the same step count and packing target, so wall time is expected within ±10% of baseline (~12–15h each). Cluster contention adds queue wait (currently ~2–3h).

## Results

*To be filled in after evals complete. Each ablation produces 5 EMA checkpoints (s1k, s2k, s3k, s4k, s5k); each is auto-converted and evaluated on:*
- `AI2ThorPT2PV2_td_ego_dir`
- `AI2ThorPT2PV2_td_path`
- `AI2ThorPT2PV2_td_path_arrow`
- `RealPT_td_path`
- `RealPT_td_path_arrow`

*With both `bagel_mot_nothink` and `bagel_mot_answeronly` configs (10 evals × 5 ckpts × 2 runs = 100 eval jobs).*

### Comparison table (placeholder)

| Run | Step | EgoDir | Path | PathArr | Real_path | Real_arr |
|---|---|---|---|---|---|---|
| mfv2k (1:1, paper) | s3k–s4k | 71.7 | 65.1 | 63.2 | 50.6 | 66.5 |
| mfv2k_v1to2 (1:2) | TBD | | | | | |
| mfv2k_v2to1 (2:1) | TBD | | | | | |
