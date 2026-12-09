# SafeVis-VLA: Language-Conditioned Visuomotor Diffusion Manipulation with CBF-QP Safety Filtering

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo%204.1-orange.svg)](https://mujoco.org/)
[![Safety](https://img.shields.io/badge/Safety-CBF--QP%20(OSQP)-green.svg)](https://osqp.org/)

A research-grade embodied AI and safe robot manipulation codebase bridging **Visuomotor Diffusion Policies** (`ResNet-18` + Pre-Pooling Language FiLM + `SpatialSoftmax` + 10-step DDIM) with **analytical Control Barrier Function Quadratic Programming (CBF-QP)** in **MuJoCo**.

![Dual-Camera Tabletop Pick-and-Place](docs/expert_frames.png)

---

## Key Empirical Results (Kaggle Tesla P100 + Local RTX 3050)

### 1. Single-Object Diffusion Policy: Safety & OOD Robustness (200 Demos, 150 Epochs, Valid Non-Overlapping Spawns)
| Model | Regime | Raw Success / Collision (`min_clr`) | **+ CBF-QP** Success / **Collision** (`min_clr`) |
| :--- | :--- | :---: | :---: |
| `No-Aug` | In-Distribution | `80%` / `10%` (`-0.0064 m`) | `60%` / **`0%`** (`+0.0248 m`) |
| `No-Aug` | OOD Visuals | `10%` / `25%` (`-0.0447 m`) | `0%` / **`0%`** (`+0.0232 m`) |
| `Vis-Aug` | In-Distribution | `65%` / `0%` (`+0.0062 m`) | `55%` / **`0%`** (`+0.0238 m`) |
| `Vis-Aug` | OOD Visuals | `15%` / `45%` (`-0.0938 m`) | `10%` / **`0%`** (`+0.0181 m`) |

### 2. Multi-Object Language-Conditioned VLA (`green cube` vs. `yellow block`, 20 Eval Episodes / Condition)
| Model | Regime | Raw Succ / Coll | **+ CBF-QP** Succ / **Coll** | Wrong-Obj Rate | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Scratch-ID` (100 demos) | ID | `25%` / `5%` | `30%` / **`0%`** | `5%` | `31.2 ms` |
| `Scratch-ID` (100 demos) | OOD | `5%` / `60%` | `0%` / **`0%`** | `0%` | `31.0 ms` |
| `ResNet18-DR+Aug` (100 demos) | ID | `15%` / `30%` | `20%` / **`0%`** | `5%` | `32.8 ms` |
| `ResNet18-DR+Aug` (100 demos) | OOD | `15%` / `30%` | `10%` / **`0%`** | `20%` | `33.1 ms` |
| **`ResNet18-Hue-300`** (300 demos) | **ID** | `50%` / `25%` | `45%` / **`0%`** | **`5%`** | `31.0 ms` |
| **`ResNet18-Hue-300`** (300 demos) | **OOD** | `35%` / `30%` | **`35%`** / **`0%`** | `15%` | `31.0 ms` |

![Multi-Object ResNet18-Hue-300 Ablation Summary](docs/ablation_v5_summary.png)

*Demo rollout under OOD lighting, camera jitter, and distractor clutter with CBF-QP active:* [docs/ood_cbf.mp4](docs/ood_cbf.mp4).

---

## Architecture

1. **Dual-Camera Multi-Object Environment (`src/safe_vla/envs/tabletop_mujoco.py`)**
   * 6-DOF velocity-actuated manipulator with gravity compensation (`gravcomp="1"`) and parallel-jaw gripper.
   * Overhead (`overhead_cam`) + egocentric wrist (`wrist_cam`) RGB streams (`96×96`).
   * Simultaneous competing objects (`green cube` vs. `yellow block`) with natural-language prompts, spherical obstacle, and deterministic OOD visual shifts.
2. **Language-Conditioned Diffusion Policy (`src/safe_vla/models/diffusion_policy.py`, `text_encoder.py`)**
   * Self-attentive Transformer text encoder conditioning `ResNet-18` (`layer2`, `12×12`) feature maps via **Language FiLM** prior to **2D Spatial-Softmax** keypoint extraction.
   * 1D temporal residual U-Net denoiser over 16-step action chunks with cosine DDPM training and 10-step DDIM receding-horizon inference (~30–32 Hz).
3. **Analytical Kinematics & CBF-QP Safety Filter (`src/safe_vla/kinematics.py`, `src/safe_vla/safety/cbf_qp.py`)**
   * Side-effect-free `KinematicsBackend` protocol (isolated `MjData` analytical Jacobians, finite-difference verified to `1e-5`).
   * Real-time `OSQP` quadratic program enforcing spherical obstacle avoidance (with velocity-lookahead $q_{\text{pred}} = q + \tau \dot{q}$), Cartesian workspace bounds, and joint limits with **0% collisions** across all CBF-filtered evaluation episodes.

## Quickstart

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run unit & closed-loop safety tests, strict type checks, and lint
pytest
mypy src tests
ruff check src tests scripts kaggle_kernel

# Collect local multi-object demonstrations
python scripts/collect_demos.py --num-episodes 40 --save-preview

# Train & evaluate locally (CUDA / RTX 3050)
python scripts/train_diffusion.py --epochs 80 --pretrained-vision --augment --save-eval-video

# Launch full GPU ablation run on Kaggle
python scripts/launch_kaggle.py --machine-shape NvidiaTeslaP100 --slug safe-vla-resnet-v5
```

## Technical Report
See the compiled 2-page IEEE technical report at [paper/SafeVis_VLA_Report.pdf](paper/SafeVis_VLA_Report.pdf) (source: [paper/main.tex](paper/main.tex)).
