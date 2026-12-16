# Project Roadmap: TDA Quant

## Phase 1: Environment & Data Plumbing [ ]
- [ ] Setup Python environment with `giotto-tda`, `pandas`, `numpy`.
- [ ] Implement data loader for S&P 500 / Ibovespa CSVs.
- [ ] Implement preprocessing pipeline (Log-returns $\to$ Scaling).

## Phase 2: The Embedding Engine [ ]
- [ ] Implement Time-Delay Embedding (TDE) module.
- [ ] Create a script to optimize $\tau$ (delay) and $d$ (dimension) using Mutual Information or False Nearest Neighbors.
- [ ] Visualize the embedded point cloud in 3D.

## Phase 3: Topological Analysis [ ]
- [ ] Implement Persistent Homology pipeline using `giotto-tda`.
- [ ] Generate Persistence Diagrams for $H_0$ and $H_1$ across sliding windows.
- [ ] Implement a function to calculate Persistence Entropy for each window.

## Phase 4: Quant Signal & Validation [ ]
- [ ] Map Persistence Entropy peaks to historical market crash dates.
- [ ] Calculate Bottleneck/Wasserstein distances between "Stable" and "Crash" regimes.
- [ ] Build a simple visualization dashboard (Time Series vs. Topological Signal).

## Phase 5: Production & Refinement [ ]
- [ ] Optimize memory usage for larger datasets.
- [ ] Backtest the signal on a secondary index (e.g., NASDAQ).
- [ ] Final code modularization and documentation.

