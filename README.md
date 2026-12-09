# MarbleSynth

**Inverse Design of Static-Bar Gravity Marble Instruments via Differentiable Pinball Optimization and RL-Guided Lookahead Search**

[Paper (PDF)](paper/MarbleSynth_Paper.pdf) · [9:16 Demo Video (MP4)](paper/marblesynth_tiktok.mp4) · [16:9 Explainer Video (MP4)](paper/marblesynth_demo.mp4) · [LaTeX Source](paper/marblesynth_paper.tex) · [1:1 Fabrication Blueprint (SVG)](paper/results/fabrication_blueprint.svg) · [Ablation Data (JSON)](paper/results/ablations.json)

---

Given an arbitrary musical score (15 to 150+ notes), **MarbleSynth** synthesizes a 2D arrangement of **100% motionless static bars** and a single launcher such that **one marble falling under Earth gravity (`g = -9.81 m/s²`)** plays every note on pitch and on time while aggressively reusing physical bars — verified by a blind global continuous-collision-detection (CCD) solver with **zero silent bumpers** and **`0.000000 ms` browser JS parity**.

![NN vs Non-NN Equal-Budget Ablations](paper/figures/fig1_nn_vs_non_nn.png)

## Key Results (Strict Blind Global CCD)

### 1. Equal-Budget NN vs. Non-NN on 30 Held-Out Scores (16–149 notes)
All beam methods share the **exact same 6-tier exact-CCD physics move generator** and **exact same wall-clock budget**:

| Method | Short (16–20n) | Medium (44–56n) | Long (90–149n) | All 30 Solve | Effective Bars Saved | Timing MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-NN: Cascade (1 bar/note) | 100% / 0.0% | 100% / 0.0% | 100% / 0.0% | 100.0% | 0.00% | 0.000 ms |
| Non-NN: Random Sync-`k` Beam | 100% / 25.0% | 60% / 25.0% | 10% / 17.8% | 56.7% | 13.92% | 0.011 ms |
| Non-NN: Strong Heuristic Sync-`k` Beam | 100% / 27.3% | 20% / 26.9% | **0% / —** | 40.0% | 10.88% | 0.020 ms |
| NN Only: Raw `MarblePilotRL` (No Beam) | 100% / 24.3% | 70% / 16.9% | **0% / —** | 56.7% | 12.05% | 0.008 ms |
| **OURS: `MarblePilotRL` + Sync-`k` Beam** | **100% / 28.5%** | **100% / 27.8%** | **90% / 25.3%** | **96.7%** | **26.36%** | **0.015 ms** |

### 2. Tight 1-Bar-per-Pitch Pinball Chambers (32 Held-Out Loops, `U = 3–7`)
Equal `64 × 180` CUDA-Graph differentiable polish budget (~700 ms on RTX 5070 Ti):
- **Non-NN Random-Init + CUDA-Graph:** `37.5%` exact (`61.9 ms` MAE)
- **Non-NN Musical-Prior + CUDA-Graph:** `46.9%` exact (`49.1 ms` MAE)
- **`SharedBarSynth-49M-RL` + CUDA-Graph:** **`78.1%` exact (`93.2%` pitch, `13.1 ms` MAE — +31.2 pts and 3.7× tighter timing)**

### 3. Physical Fabrication Robustness & 1:1 Passive Blueprint
![Move Ablation & Fabrication Robustness](paper/figures/fig2_robustness_and_tiers.png)

- Empirical Lyapunov divergence (`λ = 0.180–0.375 / bounce`) reveals an open-loop physical horizon of `~10–17` bounces for tabletop builds.
- **CRN `RobustPolish`** (Common-Random-Numbers domain-randomized GPU polish over 16 noisy clones) boosts build yield by **+8.2 to +11.5 pts** across CNC, Laser-Cut, Fine/Standard 3D-Print, and Hand-Assembled tolerances.
- Enforcing `e <= 0.94` yields a **100% passive 3-bar, 7-note blueprint** ([fabrication_blueprint.svg](paper/results/fabrication_blueprint.svg)) with **100%** survival up through Standard 3D Print (`±0.50 mm, ±0.25°`) and **90.8%** hand-assembled.

## Reproducing Paper Benchmarks

```bash
pip install -r requirements.txt
# Run NN vs Non-NN ablations (Experiments A, B, and C)
python paper/run_ablations.py
# Run Lyapunov horizon, CRN RobustPolish, and 1:1 SVG blueprint export (Experiment D)
python paper/robustness_study.py
```
