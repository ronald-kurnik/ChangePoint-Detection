# CUSUM Change Point Detection for Noisy Sensor Data (Online vs. Offline)

**CUSUM (Cumulative Sum)** is a sequential analysis technique used to detect small, persistent shifts (change points) in the mean of a time series by accumulating deviations from a target value over time. Because it sums deviations rather than evaluating single points in isolation, it detects subtle drifts much faster than standard threshold-based charts while resisting isolated noise spikes.

This guide covers both **Online (real-time streaming)** and **Offline (retrospective historical)** implementations in Python, specifically hardened for noisy sensor data.

---

## 1. Repository Files

* [`README.md`](cusum_change_point_detection.md) — Overview, plain-text equations, and parameter tuning guide.
* [`online_cusum.py`](online_cusum.py) — Real-time streaming CUSUM implementation with spike filtering and automatic baseline recalibration.
* [`offline_global_cusum.py`](offline_global_cusum.py) — Retrospective global CUSUM with bootstrap permutation testing and recursive binary segmentation.

### Prerequisites
Install the required dependencies before running the scripts:

```bash
pip install numpy matplotlib
```

---

## 2. Online vs. Offline CUSUM at a Glance

| Feature | Online CUSUM (Tabular) | Offline CUSUM (Global Residual) |
| :--- | :--- | :--- |
| **Script** | [`online_cusum.py`](online_cusum.py) | [`offline_global_cusum.py`](offline_global_cusum.py) |
| **Use Case** | Real-time streaming, live alerting, edge devices | Historical batch analysis, post-mortem logs |
| **Data Access** | Causal (looks only at past & current samples) | Retrospective (looks at past & future samples) |
| **Warm-up Period** | Required to estimate initial baseline mean and noise | None (uses the entire recording immediately) |
| **Detection Delay** | Triggers a few samples *after* a shift starts (`ARL₁`) | Zero delay (pinpoints exact shift index) |
| **Accumulator Shape** | Two one-sided sawtooth curves (`C+` and `C-`) bounded at `0` | Single continuous mountain/valley curve (`S[t]`) |

---

## 3. Case 1: Online CUSUM (Real-Time Streaming)

### How It Works
To detect both upward and downward shifts from a baseline mean (`μ₀`) in real time, a two-sided tabular CUSUM tracks two running sums at each time step `t`:

* **Upper CUSUM (detects upward shifts):**
  `C+[t] = max(0, C+[t-1] + (x[t] - μ₀ - k))`

* **Lower CUSUM (detects downward shifts):**
  `C-[t] = max(0, C-[t-1] + (μ₀ - k - x[t]))`

*(Initialized at `C+[0] = 0` and `C-[0] = 0`)*

A **change point alarm** fires when either `C+[t] > h` or `C-[t] > h`. Once triggered, the exact time the drift began is estimated by tracing backward to the last sample index where that cumulative sum was `0`.

### Sensitivity Parameters (`k` and `h`)
Parameters are scaled to the process standard deviation (`σ`):

* **Reference Value (`k`):**
  `k = (δ * σ) / 2` *(commonly `0.5 * σ`)*
  Acts as a noise filter. `δ` is the target shift size (in standard deviations) you want to catch. Smaller `k` increases sensitivity to tiny drifts; larger `k` ignores minor fluctuations.
* **Decision Interval (`h`):**
  `h = H * σ` *(commonly `4 * σ` to `5 * σ`)*
  Sets the alarm threshold. Smaller `h` catches shifts faster (lower detection delay) but increases false alarms; larger `h` reduces false positives at the cost of slower detection.

### Handling Sensor Noise & Outliers
1. **3-Point Rolling Median Pre-Filter:** Strips out massive single-sample glitches before they enter the cumulative sum.
2. **Robust Baseline Estimation (Median & MAD):** During warm-up calibration, `μ₀` is estimated using the median, and `σ` is estimated using the Median Absolute Deviation (`σ = 1.4826 * median(|x - μ₀|)`).
3. **Automatic Re-Calibration:** Upon detecting a shift, the accumulators reset to `0` and the detector re-learns the new regime's baseline so it does not fire repeated alarms on the same shift.

### Running the Online Script & Output
Run [`online_cusum.py`](online_cusum.py) to generate the diagnostic chart:

```bash
python online_cusum.py
```

![Online CUSUM Detection Plot](online_cusum_clean.png)

---

## 4. Case 2: Offline CUSUM (Retrospective Global Analysis)

### How It Works
When analyzing a complete historical recording, you do not need a warm-up period or a lagging threshold `h`. Instead, you compute the **cumulative sum of residuals from the segment mean (`x_mean`)** across the entire dataset:

* **Global Cumulative Sum:**
  `S[t] = sum(x[i] - x_mean)  for i = 1 to t`

* **Magnitude of Shift Statistic:**
  `S_diff = max(S) - min(S)`

* **Change Point Location:**
  `cp = argmax(|S[t]|)`

Whenever the underlying mean shifts upward or downward, `S[t]` changes slope sharply, forming a distinct peak or valley right at the change point index.

### Significance Testing & Multi-Regime Detection
1. **Bootstrap Permutation Test:** To confirm a peak in `S[t]` is a real regime shift rather than random noise, the segment is randomly shuffled `N` times (e.g., `500` bootstraps). If the real `S_diff` exceeds `99%` of the shuffled `S_diff` values (`confidence = 0.99`), the change point is accepted.
2. **Recursive Binary Segmentation:** Once a change point is confirmed at index `cp`, the dataset is split into `[start : cp]` and `[cp : end]`, and the test repeats recursively on each half to find multiple consecutive shifts.

### Running the Offline Script & Output
Run [`offline_global_cusum.py`](offline_global_cusum.py) to generate the diagnostic chart:

```bash
python offline_global_cusum.py
```

![Offline Global CUSUM Detection Plot](offline_global_cusum.png)

---

## 5. Practical Tuning Summary

* **Multi-Sample Glitches:** If sensor spikes last 2–3 samples instead of 1, increase `median_window` from `3` to `5` or `7`.
* **Autocorrelated Sensors:** For slow-moving signals (such as temperature probes), adjacent readings are correlated, which causes standard MAD to underestimate `σ`. Increase `h_mult` to `7.0`–`10.0` (Online) or `min_size` to `50`+ (Offline), or run CUSUM on first-order differences (`x[t] - x[t-1]`).
