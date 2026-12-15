from collections import deque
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


class OnlineCUSUM:

    def __init__(
        self,
        warmup_size=40,
        delta=1.0,
        h_mult=5.0,
        median_window=3,
        recalibrate_on_alarm=True,
    ):
        self.warmup_size = warmup_size
        self.delta = delta
        self.h_mult = h_mult
        self.recalibrate_on_alarm = recalibrate_on_alarm

        self.filter_window = deque(maxlen=median_window)
        self.warmup_buffer = []
        self.is_calibrated = False

        self.mu_0 = 0.0
        self.sigma = 1.0
        self.k = 0.0
        self.h = 0.0

        self.c_pos = 0.0
        self.c_neg = 0.0
        self.step = -1
        self.last_zero_pos = 0
        self.last_zero_neg = 0

        self.history = {
            "filtered": [],
            "mu_0": [],
            "c_pos": [],
            "c_neg": [],
            "h": [],
            "alarms": [],
            "estimated_starts": [],
        }

    def _calibrate(self):
        data = np.array(self.warmup_buffer)
        self.mu_0 = np.median(data)
        mad = np.median(np.abs(data - self.mu_0))
        self.sigma = 1.4826 * mad if mad > 0 else np.std(data)

        self.k = (self.delta * self.sigma) / 2.0
        self.h = self.h_mult * self.sigma
        self.is_calibrated = True

    def update(self, raw_x):
        self.step += 1

        # Pre-filter single-point sensor spikes
        self.filter_window.append(raw_x)
        x = np.median(self.filter_window)
        self.history["filtered"].append(x)

        if not self.is_calibrated:
            self.warmup_buffer.append(x)
            self.history["mu_0"].append(np.nan)
            self.history["c_pos"].append(0.0)
            self.history["c_neg"].append(0.0)
            self.history["h"].append(np.nan)

            if len(self.warmup_buffer) >= self.warmup_size:
                self._calibrate()
                self.last_zero_pos = self.step
                self.last_zero_neg = self.step
            return {"alarm": False, "status": "calibrating"}

        self.c_pos = max(0.0, self.c_pos + (x - self.mu_0 - self.k))
        self.c_neg = max(0.0, self.c_neg + (self.mu_0 - self.k - x))

        if self.c_pos == 0.0:
            self.last_zero_pos = self.step
        if self.c_neg == 0.0:
            self.last_zero_neg = self.step

        self.history["mu_0"].append(self.mu_0)
        self.history["c_pos"].append(self.c_pos)
        self.history["c_neg"].append(self.c_neg)
        self.history["h"].append(self.h)

        alarm_type = None
        estimated_start = None

        if self.c_pos > self.h:
            alarm_type = "UPWARD_SHIFT"
            estimated_start = self.last_zero_pos
        elif self.c_neg > self.h:
            alarm_type = "DOWNWARD_SHIFT"
            estimated_start = self.last_zero_neg

        if alarm_type:
            self.history["alarms"].append((self.step, alarm_type))
            self.history["estimated_starts"].append(estimated_start)

            self.c_pos = 0.0
            self.c_neg = 0.0
            if self.recalibrate_on_alarm:
                self.warmup_buffer = []
                self.is_calibrated = False

            return {
                "alarm": True,
                "type": alarm_type,
                "detected_at": self.step,
                "estimated_start": estimated_start,
            }

        return {"alarm": False}


if __name__ == "__main__":
    sensor_stream = generate_shared_signal()

    detector = OnlineCUSUM(
        warmup_size=40, delta=1.0, h_mult=5.0, recalibrate_on_alarm=True
    )
    for reading in sensor_stream:
        detector.update(reading)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    # Top Plot
    ax1.plot(sensor_stream, color="#2b5c8f", alpha=0.35, label="Raw Signal")
    ax1.plot(
        detector.history["filtered"],
        color="#1f77b4",
        linewidth=1.5,
        label="Filtered Signal",
    )
    ax1.plot(
        detector.history["mu_0"],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Baseline (μ₀)",
    )

    for i, start_idx in enumerate(detector.history["estimated_starts"]):
        ax1.axvline(
            start_idx,
            color="orange",
            linestyle="--",
            linewidth=2,
            label="Est. Shift Start" if i == 0 else "",
        )
    for i, (alarm_idx, _) in enumerate(detector.history["alarms"]):
        ax1.axvline(
            alarm_idx,
            color="red",
            linestyle="-",
            linewidth=2,
            label="Alarm Triggered" if i == 0 else "",
        )

    ax1.set_title("Online CUSUM: Sequential Change Point Detection", pad=32)
    ax1.set_ylabel("Sensor Value")
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        fontsize=8.5,
        frameon=True,
    )
    ax1.grid(True, alpha=0.3)

    # Bottom Plot
    ax2.plot(
        detector.history["c_pos"],
        color="#2ca02c",
        linewidth=1.8,
        label="Upper CUSUM (C+)",
    )
    ax2.plot(
        detector.history["c_neg"],
        color="#9467bd",
        linewidth=1.8,
        label="Lower CUSUM (C-)",
    )
    ax2.plot(
        detector.history["h"],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Threshold (h)",
    )

    ax2.set_title("Online CUSUM Accumulators")
    ax2.set_xlabel("Time Step (Sample Index)")
    ax2.set_ylabel("Cumulative Deviation")
    ax2.legend(loc="upper left", ncol=3, fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("online_cusum_clean.png", dpi=150)
    plt.close()
    print("Saved online_cusum_clean.png")
