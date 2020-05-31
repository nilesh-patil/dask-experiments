"""Turn one light curve into a fixed-length feature vector.

This is the per-star work that the whole project is about parallelising.
The slow part is the Lomb-Scargle periodogram: for every star we scan close to a
hundred thousand trial frequencies, and that scan is what dominates the
runtime once you have tens of thousands of stars.

The features themselves are the usual variability statistics people feed
to a classifier - a period, an amplitude, a handful of shape and scatter
numbers. Nothing here is novel; it is a deliberately small, honest set.
"""

import numpy as np
from scipy import stats
from astropy.timeseries import LombScargle


FEATURE_NAMES = [
    "n_obs",
    "mean_mag",
    "std_mag",
    "amplitude",
    "mad",
    "skew",
    "kurtosis",
    "beyond1std",
    "period",
    "ls_power",
    "folded_amplitude",
    "eta",
]


def best_period(time, mag, mag_err=None, min_period=0.1, max_period=600.0):
    """Lomb-Scargle best period and the normalised power at that peak.
    Photometric errors, when given, down-weight the noisy points."""
    ls = LombScargle(time, mag, mag_err)
    freq, power = ls.autopower(
        minimum_frequency=1.0 / max_period,
        maximum_frequency=1.0 / min_period,
        samples_per_peak=5,
    )
    i = int(np.argmax(power))
    return 1.0 / freq[i], float(power[i])


def folded_amplitude(time, mag, period, n_bins=20):
    """Amplitude of the phase-folded curve, binned so a few outliers do
    not blow it up. A real period lines the points up into a clean shape
    and this gets large; noise leaves it flat."""
    phase = (time / period) % 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    medians = []
    for b in range(n_bins):
        vals = mag[idx == b]
        if len(vals):
            medians.append(np.median(vals))
    if len(medians) < 2:
        return 0.0
    return float(np.max(medians) - np.min(medians))


def eta(mag):
    """von Neumann ratio - mean square successive difference over variance.
    Small for smooth (correlated) curves, near 2 for white noise."""
    var = np.var(mag)
    if var == 0:
        return 0.0
    diffs = np.diff(mag)
    return float(np.mean(diffs ** 2) / var)


def extract_features(time, mag, mag_err=None):
    """Compute the feature vector for one light curve. Returns a dict
    keyed by FEATURE_NAMES."""
    time = np.asarray(time, dtype=float)
    mag = np.asarray(mag, dtype=float)
    order = np.argsort(time)
    time, mag = time[order], mag[order]

    mean = float(np.mean(mag))
    std = float(np.std(mag))
    p5, p95 = np.percentile(mag, [5, 95])
    mad = float(np.median(np.abs(mag - np.median(mag))))
    beyond = float(np.mean(np.abs(mag - mean) > std)) if std > 0 else 0.0

    err = np.asarray(mag_err, dtype=float)[order] if mag_err is not None else None
    period, power = best_period(time, mag, err)

    return {
        "n_obs": len(mag),
        "mean_mag": mean,
        "std_mag": std,
        "amplitude": float(p95 - p5),
        "mad": mad,
        "skew": float(stats.skew(mag)),
        "kurtosis": float(stats.kurtosis(mag)),
        "beyond1std": beyond,
        "period": period,
        "ls_power": power,
        "folded_amplitude": folded_amplitude(time, mag, period),
        "eta": eta(mag),
    }
