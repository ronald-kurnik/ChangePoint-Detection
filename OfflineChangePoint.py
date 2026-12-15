import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_shared_signal():
    """Shared 3-regime noisy sensor signal with two single-point glitches."""
    np.random.seed(10)
    seg1 = np.random.normal(50.0, 1.5, 120)
    seg2 = np.random.normal(52.5, 1.5, 120)
    seg3 = np.random.normal(48.0, 1.5, 120)
    signal = np.concatenate([seg1, seg2, seg3])

    # Inject single-point sensor glitches
    signal[40] = 80.0
    signal[180] = 10.0
    return signal


def rolling_median_1d(arr, window=3):
    pad = window // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=1)


def offline_global_cusum(
    raw_data, min_size=30, n_bootstraps=500, confidence=0.99, median_window=3
):
    raw_data = np.asarray(raw_data, dtype=float)
    data = rolling_median_1d(raw_data, window=median_window)
    n = len(data)
    change_points = []

    def _find_cp(start, end):
        if end - start < 2 * min_size:
            return

        segment = data[start:end]
        seg_mean = np.mean(segment)
        cusum_curve = np.cumsum(segment - seg_mean)
        s_diff = np.max(cusum_curve) - np.min(cusum_curve)

        rng = np.random.default_rng(42)
        exceed_count = 0
        for _ in range(n_bootstraps):
            shuffled = rng.permutation(segment)
            boot_cusum = np.cumsum(shuffled - seg_mean)
            if (np.max(boot_cusum) - np.min(boot_cusum)) >= s_diff:
                exceed_count += 1

        p_val = exceed_count / n_bootstraps
        if (1.0 - p_val) >= confidence:
            local_cp = int(np.argmax(np.abs(cusum_curve)))
            global_cp = start + local_cp

            if min_size <= local_cp <= (end - start - min_size):
                change_points.append(global_cp)
                _find_cp(start, global_cp)
                _find_cp(global_cp, end)

    _find_cp(0, n)
    change_points.sort()

    mu_arr = np.zeros(n)
    boundaries = [0] + change_points + [n]
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        mu_arr[s:e] = np.mean(data[s:e])

    global_cusum_curve = np.cumsum(data - np.mean(data))
    return change_points, {
        "filtered": data,
        "mu": mu_arr,
        "global_cusum": global_cusum_curve,
    }


if __name__ == "__main__":
    signal = generate_shared_signal()

    cps, track = offline_global_cusum(signal, min_size=30, confidence=0.99)
    print(f"Exact Offline Change Points Detected at indices: {cps}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    # Top Plot
    ax1.plot(signal, color="#2b5c8f", alpha=0.35, label="Raw Signal")
    ax1.plot(
        track["filtered"],
        color="#1f77b4",
        linewidth=1.5,
        label="Filtered Signal",
    )
    ax1.plot(
        track["mu"],
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="Exact Regime Mean",
    )

    for i, cp in enumerate(cps):
        ax1.axvline(
            cp,
            color="darkorange",
            linestyle="-",
            linewidth=2.2,
            label="Exact Change Point" if i == 0 else "",
        )

    ax1.set_title(
        "True Offline CUSUM: Retrospective Global Change Point Detection", pad=32
    )
    ax1.set_ylabel("Sensor Value")
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        fontsize=9,
        frameon=True,
    )
    ax1.grid(True, alpha=0.3)

    # Bottom Plot
    ax2.plot(
        track["global_cusum"],
        color="#d62728",
        linewidth=2,
        label="Global CUSUM: Σ(x - x̄)",
    )
    ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
    for cp in cps:
        ax2.axvline(
            cp, color="darkorange", linestyle="--", linewidth=1.5, alpha=0.8
        )

    ax2.set_title(
        "Global Cumulative Sum of Residuals (Sharp Vertices = Regime Shifts)"
    )
    ax2.set_xlabel("Time Step (Sample Index)")
    ax2.set_ylabel("Cumulative Residual Sum")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("offline_global_cusum.png", dpi=150)
    plt.close()
    print("Saved offline_global_cusum.png")
