# Performance Evaluation
**Group 8 · SRM University AP**

## Table 1: End-to-End Latency per Component (ms)

| Component | URL Model | Website Model | Email Model |
|-----------|-----------|---------------|-------------|
| Feature Extraction (ms) | 0.0264 ± 0.0161 | 0.6365 ± 0.3756 | 0.4671 ± 0.1277 |
| Sklearn Inference (ms) | 13.5230 ± 1.1570 | 13.2580 ± 0.8560 | 0.1145 ± 0.0341 |
| SHA3-256 Commitment (ms) | 0.0042 ± 0.0044 | 0.0035 ± 0.0013 | 0.0550 ± 0.0180 |
| Surrogate Inference (ms) | 0.1150 ± 0.0380 | 0.1717 ± 0.1604 | 0.1674 ± 0.0551 |

## Table 2: Surrogate Training Time

| Model | Training Samples | Epochs | Training Time (ms) |
|-------|-----------------|--------|-------------------|
| URL (111-dim RF) | 200 | 200 | 2892.1 |
| Website (87-dim RF) | 200 | 200 | 337.2 |
| Email (3000-dim SVC) | 200 | 200 | 608.9 |

**Surrogate Accuracy vs Original RF (URL model):** 74.5%

## Table 4: Model Complexity

| Property | URL Model | Website Model | Email Model |
|----------|-----------|---------------|-------------|
| Algorithm | RandomForest | RandomForest | LinearSVC + TF-IDF |
| Features | 111 | 87 | 3000 (TF-IDF) |
| Estimators / Params | 100 trees | 100 trees | C=1.0, vocab=3000 |
| Max Depth | 42 | 32 | — (linear) |
| Classes | [0, 1] | [legitimate, phishing] | [0, 1] |
| ZK Surrogate | 2-layer MLP | 2-layer MLP | 2-layer MLP |