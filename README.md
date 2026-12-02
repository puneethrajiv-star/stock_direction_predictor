# AAPL Next-Day Price Direction Classifier (LightGBM)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-9ACD32)](https://lightgbm.readthedocs.io/)
[![Data Source](https://img.shields.io/badge/Data-Yahoo%20Finance-6001D2)](https://pypi.org/project/yfinance/)
[![Status](https://img.shields.io/badge/Baseline-Completed-success)]()

A time-series binary classification baseline that predicts whether Apple Inc. (`AAPL`) will close higher or lower on the next trading day using historical OHLCV (Open, High, Low, Close, Volume) data. 

Designed with strict chronological splitting and leak-free preprocessing to establish a realistic benchmark before introducing technical indicators or alternative sentiment features.

---

##  Table of Contents
- [Problem Formulation](#-problem-formulation)
- [Dataset & Chronological Split](#-dataset--chronological-split)
- [Preprocessing & Modeling Pipeline](#-preprocessing--modeling-pipeline)
- [Evaluation & Diagnostic Analysis](#-evaluation--diagnostic-analysis)
- [Repository Structure](#-repository-structure)
- [Local Setup & Reproduction](#-local-setup--reproduction)
- [Known Limitations & Roadmap](#-known-limitations--roadmap)

---

## Problem Formulation

Financial time series are noisy, non-stationary, and prone to look-ahead bias if evaluated with standard random K-Fold splits. This repository frames next-day direction as a supervised binary classification task:

$$\text{Target}_t = \begin{cases} 1 & \text{if } \text{Close}_{t+1} > \text{Close}_t \quad (\text{Upward Move}) \\ 0 & \text{if } \text{Close}_{t+1} \le \text{Close}_t \quad (\text{Downward / Flat Move}) \end{cases}$$

---

## Dataset & Chronological Split

Historical daily market data is fetched programmatically via `yfinance`. To simulate live out-of-sample deployment and prevent temporal data leakage, the dataset is partitioned strictly by date:

| Split | Date Range | Trading Days (`N`) | Class Distribution (`0` / `1`) | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `2020-01-01` → `2025-01-01` | 501 | 219 Down / 282 Up | Model training & scaler fitting |
| **Test** | `2025-01-02` → `2026-05-10` | 337 | 161 Down / 176 Up | Out-of-sample walk-forward evaluation |

* **Input Features (5):** `Open`, `High`, `Low`, `Close`, `Volume` at day $t$.
* **Label Construction:** Generated via `.shift(-1)` on the `Close` series; trailing `NaN` rows at the boundary of each split are dropped independently so no future close prices bleed across the train/test boundary.

---

## Preprocessing & Modeling Pipeline

1. **Outlier-Resistant Scaling (`RobustScaler`):**  
   Financial volume and price ranges exhibit heavy tails during earnings and macro events. `RobustScaler` (centering on median and scaling by IQR) is fit **exclusively on `X_train`** and applied to `X_test` to avoid distributional leakage.
2. **Constrained Gradient Boosted Trees (`LGBMClassifier`):**  
   Shallow trees are enforced to prevent memorization of daily price noise:
   * `objective='binary'`
   * `num_leaves=7` & `min_child_samples=10` (regularizes tree depth and leaf support)
   * `learning_rate=0.05`
   * `class_weight='balanced'` & `scale_pos_weight` (ratio of negative-to-positive training samples: `219 / 282 ≈ 0.7766`)
   * `random_state=42`
3. **Feature Attribution:**  
   Extracts split-based `feature_importances_` across the 5 raw OHLCV inputs to verify which price/volume dimensions drive tree splits.

---

## Evaluation & Diagnostic Analysis

Evaluated on **337 unseen trading days** (`2025-01-02` to `2026-05-10`):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 (Down / Flat)** | 0.49 | 0.34 | 0.40 | 161 |
| **1 (Up)** | 0.53 | 0.68 | 0.60 | 176 |
| **Macro Avg** | **0.51** | **0.51** | **0.50** | **337** |
| **Weighted Avg** | **0.51** | **0.52** | **0.50** | **337** |

* **Overall Out-of-Sample Accuracy:** **52.0%** (`0.52`)

### Key Takeaways from the Baseline
* **Signal-to-Noise Ceiling on Raw OHLCV:** Achieving ~52% accuracy aligns with weak-form market efficiency—raw daily price levels alone carry minimal predictive edge without relative momentum or volatility context.
* **Bullish Prediction Bias:** Despite class balancing, the model favors Class `1` (`0.68` recall vs. `0.34` recall for Class `0`), reflecting the underlying upward drift of `AAPL` in the training regime.
* **Non-Stationarity of Raw Price Levels:** Feeding unadjusted `Close`/`Open` values (even after `RobustScaler`) means tree thresholds learned on 2020–2024 price regimes struggle when `AAPL` trades at higher nominal price levels in 2025–2026.

---

## Repository Structure

```text
├── lightgbm_directional.ipynb   # End-to-end data ingestion, scaling, LightGBM training & feature importance plot
└── README.md                    # Project documentation and benchmark results
