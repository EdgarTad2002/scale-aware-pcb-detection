# Scale-Aware Ensemble Framework for PCB Component Detection

Training, evaluation, and benchmarking codebase for detecting electronic components on discarded printed circuit boards (PCBs) in automated e-waste recycling across four target classes: **Capacitor**, **Connector**, **Electrolytic Capacitor**, and **IC**.

## Architecture

![Scale-Aware Ensemble Framework Architecture](assets/architecture.png)

## Framework Components

- **In-Network Illumination-Gated Retinex (`igr_stem.py`)**: Layer-0 multi-scale edge-preserving Retinex decomposition, shadow/glare masking, pixel-wise differentiable gamma prediction, and FiLM feature conditioning.
- **Scale-Aware Optimization (`agwd_ota_loss.py`, `squared_dice_loss.py`)**: Area-gated Anisotropic Gaussian Wasserstein Distance with Jeffreys KL-divergence (`AGWD-OTA`) combined with class-averaged Squared-Dice loss (`λ_dice = 0.50`, `ε = 0.01`) to preserve small-capacitor gradients.
- **Auxiliary Multi-Scale & Axial Modules (`fg_csfa_neck.py`, `aca_supcon.py`)**: Frequency-gated `P2 → P3` Space-to-Depth alignment (`FG-CSFA`) and orthogonal `1×11` / `11×1` axial strip context (`ACA`) used inside `M4` (`PhysOT-YOLO26s`).
- **Complementary Detector Fusion (`tools/evaluate_champion_audit.py`)**: Weighted Boxes Fusion (`WBF`, `IoU = 0.50`) combining `YOLOv12s` (`M1`) with scale-aware NMS-free `YOLO26s` specialists (`M2`–`M4`).

## Key Benchmark Results

### Native `1280 × 1280` Benchmark (`D_clean`, 44 test boards, NVIDIA H100 FP32 batch-1)

| Model / Ensemble | mAP50 (%) | mAP50:95 (%) | Cap AP50 (%) | Recall (%) | F1 (%) | Speed (FPS) | Active Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1`: YOLOv12s (`D_CP`) | 66.16 | 45.45 | 43.43 | 49.42 | 54.88 | 69.79 | 9.23M |
| `M2`: Crop YOLO26s (`D_mix`) | 66.56 | 45.48 | 39.67 | 51.23 | 52.87 | **89.99** | 9.47M |
| `M3`: YOLO26s AGWD+SDice (`D_clean`) | 64.99 | 43.93 | 44.12 | **54.80** | 54.10 | 89.85 | 9.47M |
| `M4`: PhysOT-YOLO26s (`D_CP`) | 62.18 | 42.87 | 43.68 | 49.48 | 54.18 | 32.52 | 10.43M |
| **Two-Model WBF (`M1 + M2`)** | 68.49 | 47.51 | 45.10 | 51.31 | 56.67 | 20.86 | 18.70M |
| **Four-Model WBF (`M1–M4`)** | **68.74** | **47.66** | **47.04** | 51.82 | **57.75** | 8.62 | 38.60M |

### Original `640 × 640` Literature Control (`D_orig`, 41 test boards)

- **YOLO26s Baseline:** `52.06%` mAP50 (`34.35%` mAP50:95)
- **Crop + AGWD/SDice (YOLO26s):** `56.05%` mAP50 (`40.02%` mAP50:95)
- **Four-Model WBF (`D_orig`):** **`58.82%`** mAP50 (**`42.59%`** mAP50:95)

## Repository Structure

```text
.
├── train.py                     # Main training entry point (YOLOv12s / YOLO26s + custom modules)
├── val.py                       # Standalone validation and metric export script
├── agwd_ota_loss.py             # AGWD-OTA scale-gated Wasserstein/KL box loss & assigner
├── squared_dice_loss.py         # Multi-scale class-averaged Squared-Dice classification loss
├── igr_stem.py                  # In-network Illumination-Gated Retinex & pixel-wise gamma stem
├── fg_csfa_neck.py              # Frequency-gated P2->P3 SPD alignment & quaternion adapter (M4)
├── aca_supcon.py                # Axial strip context & training-only contrastive head (M4)
├── bbox_copy_paste.py           # Offline micro-capacitor copy-paste augmentation (D_CP)
├── build_capacitor_bank.py      # Capacitor patch bank extractor for D_CP
├── data/                        # PCB-Vision RGB spectral contrast priors JSON
├── configs/                     # Audit and experiment configuration manifests
├── tools/                       # Dataset builders, WBF evaluation, and H100 speed benchmarking
├── sbatch/                      # SLURM job scripts for cluster execution
└── tests/                       # Unit tests for dataset preparation, audit, and benchmarking
```

*(Large binary artifacts—datasets, trained weights in `ensemble_champions/`, evaluation outputs in `results/`, and local manuscript files—are excluded via `.gitignore`.)*

## Verification & Quick Commands

Run syntax checks and unit tests:
```bash
python3 -m py_compile *.py tools/*.py tests/*.py
python3 -m pytest tests/ -q
```

Evaluate the `1280 px` specialist checkpoints and WBF ensembles:
```bash
python3 tools/evaluate_champion_audit.py --config configs/champion_audit.json
```

Run the H100 FP32 batch-1 latency benchmark:
```bash
python3 tools/benchmark_speed.py --weights ensemble_champions/2_yolo26s_crop_specialist.pt --imgsz 1280
```
