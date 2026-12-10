# Multi-Objective Graph Partitioning with GNN + Reinforcement Learning

Course project 3 — *New Trends in AI* (GNN + RL undergraduate project assignment).

**Team:** _name (ID)_, _name (ID)_  **Instructor:** _name_

A GNN-based PPO agent splits a graph into k balanced parts while cutting as few edges as possible.
It assigns one node at a time. The agent is compared with:

- classical heuristics: random, LDG greedy, spectral, Kernighan–Lin, and METIS if installed;
- PPO without a GNN encoder (MLP);
- a GNN without RL (a GAP-style unsupervised model).

Experiments use 5 seeds, an ablation study, robustness/generalisation tests and a reward-weight
sensitivity sweep.

The full design (MDP definition, features, model, protocol, schedule) is in
[docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

---

## 1. Requirements

- Python 3.10+ (developed with 3.12 on Windows 11)
- PyTorch, PyTorch Geometric, Gymnasium, NetworkX, NumPy, SciPy, pandas, Matplotlib, PyYAML, pytest

```powershell
pip install -r requirements.txt
```

**Optional:**

- `pip install pymetis` adds the METIS baseline. It is skipped automatically if it is missing.
- GPU: install the CUDA build of PyTorch from https://pytorch.org. The code uses CUDA automatically
  when `device: auto`.

## 2. Project layout

```
configs/default.yaml     full experiment settings and every hyper-parameter
configs/quick.yaml       tiny settings to check the pipeline works (minutes)
gpart/graphs.py          graph generators (ER, BA, SBM, RGG, WS), real graphs, perturbation, BFS order
gpart/env.py             Gymnasium environment (state, action mask, reward)
gpart/metrics.py         edge cut, imbalance, capacity, violation
gpart/baselines.py       random, LDG, spectral, Kernighan–Lin, METIS
gpart/models.py          GNN encoders (SAGE/GAT/GCN/GIN/MLP) + part-equivariant actor-critic
gpart/ppo.py             PPO trainer (GAE, clipping, masking, validation, checkpoints)
gpart/gap.py             GNN-without-RL baseline (GAP-style loss + capacity repair)
gpart/inference.py       batched / timed decoding of a trained policy
gpart/experiments.py     run grid, test sets, evaluation, summary tables, significance tests
gpart/plotting.py        every figure for the report and slides
scripts/                 command-line entry points (see below)
tests/test_core.py       unit / sanity tests
docs/                    plan, report (Project3_Report.docx), presentation (Project3_Presentation.pptx), outlines
```

## 3. How to run

Run every command from the project folder.

**Step 1 — sanity tests (about 1 minute)**

```powershell
python -m pytest -q tests
```

**Step 2 — quick end-to-end run (a few minutes on CPU; output goes to `runs_quick/` and `results_quick/`)**

```powershell
python scripts/run_all.py --quick
```

**Step 3 — full experiments (output goes to `runs/` and `results/`; 83.5 minutes for all 45 runs on a laptop CPU)**

You can do it all in one go:

```powershell
python scripts/run_all.py
```

Or stage by stage. A run that has already finished is skipped, so you can stop and restart at any
time. You can also run different seeds in separate terminals.

```powershell
python scripts/run_all.py --stages main --seeds 0
python scripts/run_all.py --stages main --seeds 1
python scripts/run_all.py --stages ablation gap sweep
python scripts/run_all.py --stages eval plot
```

**Optional — real-world SNAP graphs (downloads about 1 MB into `data/snap/`)**

```powershell
python scripts/download_snap.py
```

**Single pieces**

```powershell
python scripts/train_ppo.py --config configs/default.yaml --variant ppo_sage --seeds 0
python scripts/train_gap.py --config configs/default.yaml --seeds 0
python scripts/evaluate.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --n-samples 8
python scripts/plot_results.py --config configs/default.yaml
```

`--n-samples 8` keeps the best of 8 sampled PPO solutions instead of the single greedy one.

## 4. Outputs

| Path | Content |
|---|---|
| `runs/<variant>/seed<k>/` | `config.json`, `meta.json`, `train_log.csv`, `best.pt` (chosen on validation), `last.pt`, `train_summary.json` (time, parameters, software versions) |
| `results/results_raw.csv` | one row per method × seed × graph |
| `results/summary.csv` / `summary.md` | mean ± std and 95% CI across seeds, per test set |
| `results/significance.csv` | Wilcoxon signed-rank tests, learned variants vs LDG |
| `results/figures/*.png, *.pdf` | training curves, results, generalisation, β sweep, runtime, example partition |

## 5. Experiment grid (configs/default.yaml)

| Group | Variants | Seeds |
|---|---|---|
| Baselines | random, LDG, spectral, Kernighan–Lin, (METIS) | 5 for seeded methods |
| Main | `ppo_sage` (proposed), `ppo_gat`, `ppo_mlp` (RL without GNN), `gap_sage` (GNN without RL) | 5 |
| Ablation | `ppo_sage_nolocal` (no local part features), `ppo_sage_randorder` (random node order) | 5 |
| Sensitivity | `sweep_beta{0,0.5,1,2,5}` with ε = 0.5 | 3 |

**Test sets** (each generated from its own seed, so there is no overlap with training or validation):

- IID graphs with 40–80 nodes
- large graphs with 200–300 nodes
- XL graphs with 800–1000 nodes
- unseen graph families (RGG, WS)
- 20% edge-rewired copies of the IID graphs
- real graphs (Karate, Les Misérables, plus SNAP if downloaded)

## 6. Datasets and licences

- Synthetic graphs are generated with NetworkX. No external data is needed.
- Karate club (Zachary, 1977) and Les Misérables (Knuth, 1993) ship with NetworkX.
- SNAP graphs come from the Stanford Network Analysis Project (https://snap.stanford.edu/data/),
  which publishes them openly for research use. Cite them as SNAP asks; the citations are printed by
  `scripts/download_snap.py`.
  - email-Eu-core: https://snap.stanford.edu/data/email-Eu-core.html (Yin et al., KDD 2017)
  - ca-GrQc: https://snap.stanford.edu/data/ca-GrQc.html (Leskovec et al., ACM TKDD 2007)
- Preprocessing (all graphs): undirected simple graph, self-loops removed, largest connected
  component, unit node and edge weights. The raw SNAP files are not included in the submission;
  `scripts/download_snap.py` fetches them.

## 7. Main result (from `results/summary.md`)

Edge-cut ratio, lower is better; mean ± std over 5 seeds, k = 4, ε = 0.05.

| Method | IID (40–80 nodes) | Large (200–300) | Real graphs |
|---|---|---|---|
| LDG (greedy) | 0.560 | 0.525 | 0.427 |
| Spectral | 0.482 | 0.479 | 0.433 |
| Kernighan–Lin | **0.404 ± 0.002** | **0.374 ± 0.003** | **0.268 ± 0.005** |
| GAP (GNN, no RL) | 0.624 ± 0.007 | 0.599 ± 0.012 | 0.658 ± 0.011 |
| PPO-MLP (RL, no GNN) | 0.524 ± 0.006 | 0.471 ± 0.005 | 0.379 ± 0.031 |
| PPO-GAT (proposed) | 0.486 ± 0.011 | 0.444 ± 0.012 | 0.362 ± 0.014 |

The GNN + PPO agent beats LDG on every test set (Wilcoxon p < 0.001) but not Kernighan–Lin.
Full tables, ablations and figures are in the report.

## 8. Reproducibility

- Every run records its config, seed, software versions and hardware (`train_summary.json`).
- Validation and test graphs are generated from fixed seeds in the config.
- The node order used at test time is the same for every streaming method (LDG, random, PPO).

## 9. Reused code and AI assistance

- Libraries: PyTorch, PyTorch Geometric (GNN layers), Gymnasium (environment API), NetworkX
  (generators, Kernighan–Lin bisection), SciPy (eigen-solvers, statistics).
- The project scaffold (code structure, environment, PPO, baselines, evaluation and plotting) was
  generated with the help of an AI coding assistant (Claude Code) and then run, checked and modified
  by the team. *Edit this statement to describe exactly what you changed yourselves.*
