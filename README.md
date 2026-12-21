<h1 align="center">Can a Toy JEPA Track a Hidden State?<br>Pilot Experiments on Constant-Velocity Motion</h1>

<p align="center">
  Yeyeong Lee<br>
  VGILab, Seoul National University<br>
  Undergraduate research project · Nov 2026
</p>

<p align="center">
  <img src="results/figures/overview.png" width="100%" alt="Velocity probe results for Exp 03 and Exp 05">
</p>

<p align="center"><i>The model sees only positions; velocity is hidden. (a) A GRU's final hidden state lets a linear probe
read velocity far better than the best possible from the last position alone. (b) But an untrained GRU already does
almost as well, and JEPA training helps at t = 1–3 while hurting at t = 6–9. Means over seeds 42, 123, 456.</i></p>

**TL;DR** This follows [jepa-mean-collapse](https://github.com/twoye0/jepa-mean-collapse): if the predictor does not
collapse, can a JEPA keep track of a state it never observes directly? We simulate 1D motion p_t = p_0 + t·v, show the
model only p_t, and train it to predict the embedding of the next observation under a frozen random target encoder.
History helps a lot (position MSE 0.52 → 0.028), and the GRU's hidden state holds velocity to probe MSE below 0.001
from t = 1 on. Yet the same holds for an untrained GRU, so none of this is evidence that JEPA training is what creates
the state. The task is also too easy: two noiseless observations already determine v.

## Setup

```bash
git clone https://github.com/twoye0/jepa-state-tracking && cd jepa-state-tracking
pip install torch numpy matplotlib
```

## Run

```bash
python experiments/exp01_history_utilization.py   # p_1 vs (p_0, p_1) as context
python experiments/exp02_state_representation.py  # velocity probe on the context encoder
python experiments/exp03_recurrent_tracking.py    # MLP vs GRU over p_0 .. p_9
python experiments/exp04_temporal_tracking.py     # probe at every time step
python experiments/exp05_training_ablation.py     # untrained vs JEPA-trained GRU, same init
python scripts/make_figure.py                     # the figure above, from the recorded numbers
```

All runs use seeds 42, 123 and 456 and finish on a CPU.

## Results

p_0, v ~ N(0, 1), p_t = p_0 + t·v. The loss is E‖ẑ_{t+1} − f_target(p_{t+1})‖² with f_target frozen at random
initialisation. Reported numbers are held-out MSEs averaged over the three seeds.

| Exp | Question | Result | Does not show |
| --- | --- | --- | --- |
| 01 | Does history help predict the next position? | Observation only 0.520 (optimum 0.5), history 0.028 (optimum 0) | Memory: history is given as input |
| 02 | Is velocity linearly decodable from the context encoder? | History features: 0.0076 before training, 0.0080 after | That training created it |
| 03 | Does a GRU keep past information? | Final velocity probe 0.0123 (MLP, optimum 1/82) vs 0.0017 (GRU) | That the predictor uses it: GRU latent MSE was worse, 0.0116 vs 0.0069 |
| 04 | When does velocity become decodable? | 0.98 at t = 0, below 0.001 from t = 1 | A JEPA-specific effect (no untrained control) |
| 05 | Is it the training? | Untrained GRU is already below 0.0004 from t = 1; training helps t = 1–3, hurts t = 6–9 | Information loss: all errors stay tiny |

<details>
<summary><b>More details</b></summary>

- **Per-step probe MSE (Exp 05).**

  | t | Untrained GRU | JEPA-trained GRU | Δ |
  | ---: | ---: | ---: | ---: |
  | 0 | 0.982213 | 0.982063 | −0.000149 |
  | 1 | 0.000354 | 0.000029 | −0.000324 |
  | 2 | 0.000300 | 0.000023 | −0.000278 |
  | 3 | 0.000342 | 0.000017 | −0.000325 |
  | 4 | 0.000071 | 0.000069 | −0.000002 |
  | 5 | 0.000050 | 0.000033 | −0.000018 |
  | 6 | 0.000021 | 0.000054 | +0.000033 |
  | 7 | 0.000014 | 0.000091 | +0.000077 |
  | 8 | 0.000009 | 0.000293 | +0.000283 |
  | 9 | 0.000007 | 0.000271 | +0.000264 |

- **Exp 01 per seed.** Observation only 0.536 / 0.550 / 0.474, history 0.067 / 0.013 / 0.006. A separate decoder maps
  predicted embeddings back to position, so its error is included.
- **Settings.** Exp 01–02: 4,096 train and 2,048 test samples, Adam 1e-3, 1,500 steps. Exp 03–05: sequence length 10,
  GRU hidden size 64, target embedding size 16. Each time step in Exp 04–05 has its own linear probe.
- **Recorded with** Python 3.9, PyTorch 2.8.0, NumPy 2.0.2. The tables are the recorded outputs of those runs.
- **Not tested.** Noisy or missing observations, changing velocity, I-JEPA or V-JEPA, and the scratchpad that motivated
  the project.

</details>

## Repository

```
experiments/   exp01 – exp05, one script each
scripts/       make_figure.py
results/       figures/overview.png
```
