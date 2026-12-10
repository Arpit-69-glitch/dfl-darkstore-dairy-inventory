# End-to-End Solver-Free Decision-Focused Inventory Optimization for Short-Shelf-Life Chilled Dairy SKUs in Urban Quick-Commerce Dark Stores

## Problem Statement

Urban quick-commerce dark stores manage daily replenishment across dozens to hundreds of short-shelf-life chilled dairy SKUs—including fresh paneer, dahi/curd, table butter, fresh cream, and pouch milk—inside strictly bounded refrigerated chiller space. Standard two-stage deep learning pipelines forecast demand using symmetric statistical losses (MSE/MAE) and pass point estimates into downstream heuristics, ignoring both asymmetric stockout-versus-spoilage economics and cross-SKU competition for limited chiller volume. Meanwhile, constrained decision-focused learning methods that embed iterative convex solvers (e.g., `cvxpylayers`) inside the training loop become computationally prohibitive as SKU counts scale.

This project designs and validates an **end-to-end, solver-free decision-focused deep learning architecture** that directly outputs joint daily replenishment orders $\mathbf{q}_t \in \mathbb{R}_{\ge 0}^N$ across a multi-period horizon. By combining a temporal sequence encoder (GRU) with a closed-form differentiable weighted-knapsack projection layer and a differentiable FIFO perishable inventory simulator, the system enforces hard shared chiller capacity constraints on every forward pass while minimizing realized holding, spoilage, and stockout costs directly via backpropagation.

## Core Mathematical Formulation

### Shared Chiller Capacity Projection

$$
\mathbf{q}_t^* = \arg\min_{\mathbf{q} \in \mathbb{R}^N} \frac{1}{2}\|\mathbf{q} - \tilde{\mathbf{q}}_t\|_2^2 \quad \text{s.t.} \quad \sum_{i=1}^N v_i q_i \le V_{\max}, \;\; 0 \le q_i \le u_i
$$

Solved via KKT conditions ($q_{i,t}^* = \operatorname{clip}(\tilde{q}_{i,t} - \lambda^* v_i, 0, u_i)$) using batched bisection in the forward pass and exact $O(N)$ active-set implicit differentiation (VJP) in a custom `torch.autograd.Function`.

### Differentiable FIFO Perishable Inventory Dynamics

Age-bucketed inventory $I_{i,t}^{(a)}$ ($a = 1, \dots, m_i$) is depleted oldest-first via pure `ReLU` recurrences to compute daily carry-over stock, expiry spoilage $e_{i,t}$, and lost sales $z_{i,t}$.

### Decision-Focused Loss

$$
\mathcal{L}_{\text{cost}}(\theta) = \sum_{t=1}^T \sum_{i=1}^N \left[ h_i \sum_{a=2}^{m_i} E_{i,t}^{(a)} + w_i e_{i,t} + p_i z_{i,t} \right]
$$

## Domain Calibration & Experimental Scope

- **5 Chilled Dairy Tiers:** Pouch Milk (2–3 days, bulky), Fresh Paneer (5–7 days, compact/high-penalty), Dahi/Curd (7–10 days), Fresh Cream (10–14 days), Table Butter (30+ days).
- **Dataset:** 30–50 `DAIRY` SKUs from a high-volume store in the Corporación Favorita Grocery Sales dataset, calibrated with realistic dark-store chiller volume ($V_{\max}$ at 70%–90% of unconstrained demand volume) and asymmetric costs $(h_i, w_i, p_i)$.
- **Baselines:** (1) Classical Base-Stock + proportional scaling, (2) Two-Stage MSE-GRU + scaling, (3) Independent Pinball-Loss GRU + scaling, and (4) Offline Hindsight LP Oracle for Decision Regret.
- **Evaluation Metrics:** Total Realized Cost, Decision Regret, Expiry Spoilage Rate (%), Fill Rate (%), Chiller Utilization (%), and Forecast RMSE (highlighting the RMSE-vs.-Cost paradox).

## Repository Structure & Quickstart

```text
.
├── configs/
│   └── default.yaml
├── data/
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
├── notebooks/
│   └── .gitkeep
├── results/
│   ├── figures/
│   │   └── .gitkeep
│   └── tables/
│       └── .gitkeep
├── src/
│   └── __init__.py
└── tests/
    └── .gitkeep
```

Set up the Python environment and install the listed dependencies:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
```

The `data/raw/` directory is ignored by Git (except its tracked `.gitkeep`), so place local source data there. Implementation modules, notebooks, and tests will be added as the research proceeds.
