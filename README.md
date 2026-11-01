# JEPA State Tracking — Pilot Experiments (Exp01–05)

## Overview

This repository contains five pilot experiments investigating whether a **toy Joint-Embedding Predictive Architecture (JEPA)** can encode information about an unobserved dynamical state from sequential observations. The longer-term motivation is to assess whether an explicit *scratchpad* could improve state tracking; **these experiments do not test a scratchpad**.

**Scope:** The model predicts the embedding of the next observation using a **frozen, randomly initialized target encoder**. This is a simplified predictive-representation model, **not a faithful implementation of I-JEPA or V-JEPA**.

## Dynamical system

We simulate one-dimensional, constant-velocity motion:

\[
p_0\sim\mathcal N(0,1),\qquad v\sim\mathcal N(0,1),\qquad p_t=p_0+tv.
\]

The latent physical state is \(s_t=(p_t,v)\), but the model observes only position \(o_t=p_t\). Velocity is constant along each trajectory. With two consecutive noiseless observations, \(v=p_1-p_0\) is exactly identifiable; consequently, this task is **not a challenging test of long-term state tracking**.

The toy JEPA objective is

\[
\mathcal L_{\mathrm{JEPA}}=\mathbb E\left[\|\hat z_{t+1}-f_{\mathrm{target}}(p_{t+1})\|_2^2\right],
\]

where the target encoder is frozen. The recurrent experiments use a GRU to process observations in sequence. Unless otherwise stated, reported metrics are held-out test MSEs averaged over seeds **42, 123, 456**.

## Experiment summary

| Experiment | Research question | Main result | What it does **not** establish |
|---|---|---|---|
| **Exp01 — History Utilization** | Does supplying observation history improve future-position prediction? | Position MSE: observation-only **0.519984**, history-based **0.028364** | Persistent memory or recurrent state tracking |
| **Exp02 — State Representation** | Is hidden velocity linearly decodable from context representations? | History-based probe MSE: before **0.007607**, after JEPA training **0.008008** | That JEPA training *created* the decodable information |
| **Exp03 — Recurrent Tracking** | Does a GRU representation retain information from past observations? | Final velocity probe MSE: observation-only **0.012294**, recurrent **0.001680** | That the predictor actually uses velocity; recurrent latent prediction was not better on average |
| **Exp04 — Temporal Tracking** | When does velocity become decodable from the recurrent hidden state? | At \(t=0\): **0.982063**; at every \(t\ge1\): below **0.001** | That one shared decoder works at all times; JEPA-specific benefit |
| **Exp05 — Training Ablation** | Does JEPA training improve decodability beyond an untrained GRU? | Training helps early timesteps but worsens probe MSE at later timesteps | Consistent improvement from JEPA training or actual memory failure |

## Exp01 — History Utilization

**Comparison:** Current position \(p_1\) versus history \((p_0,p_1)\) as context for predicting the target embedding of \(p_2\). A separately trained decoder converts predicted embeddings to position estimates.

| Seed | Observation-only position MSE | History-based position MSE |
|---|---:|---:|
| 42 | 0.536195 | 0.066656 |
| 123 | 0.549572 | 0.012608 |
| 456 | 0.474184 | 0.005827 |
| **Mean** | **0.519984** | **0.028364** |

For this Gaussian setup, the optimal position MSE from \(p_1\) alone is **0.5**; from \((p_0,p_1)\), it is **0**. The measured difference is consistent with these information limits. However, history was directly supplied as input, and the position metric includes decoder error (not independently isolated).

**Script:** `experiments/exp01_history_utilization.py`

## Exp02 — State Representation

A linear probe predicts velocity from **frozen** context-encoder features, comparing randomly initialized versus JEPA-trained encoders.

| Context | Before training | After JEPA training | Bayes-optimal MSE |
|---|---:|---:|---:|
| Position only \(p_1\) | 0.507080 | 0.506268 | 0.5 |
| History \((p_0,p_1)\) | 0.007607 | 0.008008 | 0 |

Velocity is already highly decodable from **untrained** history features. JEPA training did not consistently improve this measure.

**Script:** `experiments/exp02_state_representation.py`

## Exp03 — Recurrent Tracking

**Comparison:** An observation-only MLP versus a GRU processing the sequence \(p_0,\ldots,p_9\). Both are trained to predict the next observation's target embedding. A linear probe predicts velocity from the final representation.

| Seed | Observation-only velocity MSE | Recurrent velocity MSE | Observation-only latent MSE | Recurrent latent MSE |
|---|---:|---:|---:|---:|
| 42 | 0.012728 | 0.001113 | 0.005225 | 0.006093 |
| 123 | 0.012650 | 0.001953 | 0.009357 | 0.023159 |
| 456 | 0.011503 | 0.001975 | 0.006198 | 0.005654 |
| **Mean** | **0.012294** | **0.001680** | **0.006927** | **0.011635** |

The theoretical optimal velocity MSE given only \(p_9\) is \(1/(1+9^2)=1/82\approx0.012195\), while full history makes velocity exactly identifiable. The GRU representation contains decodable history information, **but its future-embedding MSE was worse on average**. Decodability does not prove use of that information by the prediction head.

**Script:** `experiments/exp03_recurrent_tracking.py`

## Exp04 — Temporal Tracking

Separate linear probes are fit at each timestep to predict velocity from the JEPA-trained GRU hidden state \(h_t\).

| Time \(t\) | Mean velocity probe MSE |
|---:|---:|
| 0 | 0.982063 |
| 1 | 0.000029 |
| 2 | 0.000023 |
| 3 | 0.000017 |
| 4 | 0.000069 |
| 5 | 0.000033 |
| 6 | 0.000054 |
| 7 | 0.000091 |
| 8 | 0.000293 |
| 9 | 0.000271 |

The optimal velocity MSE is **1** at \(t=0\), because only \(p_0\) is available, and **0** for \(t\ge1\). The observed probe results closely track this information boundary. However, **each timestep has its own fitted probe**, and no untrained-GRU control was included in this experiment.

**Script:** `experiments/exp04_temporal_tracking.py`

## Exp05 — JEPA Training Effect Ablation

The **same initial GRU weights**, data, and probe procedure are used for two conditions: an untrained GRU and a JEPA-trained GRU. Separate linear probes at each timestep measure velocity decodability.

Define \(\Delta(t)=\mathrm{MSE}_{\mathrm{trained}}(t)-\mathrm{MSE}_{\mathrm{untrained}}(t)\); negative values favor the trained GRU.

| Time \(t\) | Untrained GRU | JEPA-trained GRU | \(\Delta(t)\) |
|---:|---:|---:|---:|
| 0 | 0.982213 | 0.982063 | -0.000149 |
| 1 | 0.000354 | 0.000029 | -0.000324 |
| 2 | 0.000300 | 0.000023 | -0.000278 |
| 3 | 0.000342 | 0.000017 | -0.000325 |
| 4 | 0.000071 | 0.000069 | -0.000002 |
| 5 | 0.000050 | 0.000033 | -0.000018 |
| 6 | 0.000021 | 0.000054 | +0.000033 |
| 7 | 0.000014 | 0.000091 | +0.000077 |
| 8 | 0.000009 | 0.000293 | +0.000283 |
| 9 | 0.000007 | 0.000271 | +0.000264 |

**Interpretation:** Even the untrained GRU supports near-perfect linear recovery of velocity after two observations. JEPA training improves probe MSE at early times (particularly \(t=1,2,3\)) but worsens it at late times (\(t=6,7,8,9\)). All post-\(t=0\) errors are small in absolute terms. A worse **linear** probe does not establish loss of information or failed state tracking.

**Script:** `experiments/exp05_training_ablation.py`

## Overall conclusions and limitations

1. **Observation history helps:** past positions improve future-position prediction in this deterministic toy system.
2. **History information is decodable:** recurrent hidden states permit accurate linear recovery of velocity after the second observation.
3. **JEPA-specific benefits are not established:** untrained GRU features already support near-perfect recovery, and JEPA training has mixed effects across timesteps.
4. **State tracking is not fully tested:** linear probing measures *decodability*, not whether a model updates an accurate belief state or uses that state in prediction.
5. **Scratchpad necessity is not tested:** no scratchpad architecture or ablation appears in Exp01–05.

These are **pilot results**, not evidence that JEPA generally succeeds or fails at state tracking. The environment has noiseless observations, constant velocity, and no missing data. Generalization to realistic partially observed dynamical systems, I-JEPA, or V-JEPA is not warranted.

## Reproducibility notes

- Original pilot setup: Python 3.9, PyTorch 2.8.0, NumPy 2.0.2.
- Main reported seeds: `42`, `123`, `456`.
- Exp01–02 used 4,096 training and 2,048 test samples, Adam with learning rate \(10^{-3}\), and 1,500 training steps.
- Exp03–05 used a sequence length of 10, GRU hidden dimension 64, and frozen target-embedding dimension 16 in the recorded setup.
- The tables above reproduce **previously recorded outputs**; no fresh run or independent verification of the original source code was performed when writing this README.

## Status

**Exp01–05: Completed and archived as pilot experiments.** No further conclusions about JEPA state tracking or scratchpad efficacy are claimed from these runs.
