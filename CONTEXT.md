# Project Context: TDA Market Regime Detector

## High-Level Goal
Detect market regime changes (specifically crashes and high-volatility shifts) by analyzing the topological shape of financial time series.

## Theoretical Foundation
1. **Time-Delay Embedding:** Use Takens' Theorem to map a 1D time series into a high-dimensional point cloud.
2. **Persistent Homology:** Apply Vietoris-Rips filtration to the point cloud to track the birth and death of topological features (0-cycles and 1-cycles).
3. **Signal Extraction:** Use Persistence Diagrams, Persistence Entropy, or Wasserstein Distances to identify structural changes in the data "shape" that precede or accompany market crashes.

## Technical Stack
- **Language:** Python 3.10+
- **TDA Library:** `giotto-tda`
- **Data Handling:** `pandas`, `numpy`
- **Visualization:** `matplotlib`
- **Preprocessing:** `scikit-learn` (StandardScaler)

## Key Constraints
- **Computational Complexity:** Aware of $O(n^3)$ complexity of VR complexes; prioritize sliding window approaches and optimized embedding parameters.
- **Data Integrity:** Focus on log-returns to ensure stationarity.

