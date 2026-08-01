"""Regenerate every figure and every number quoted in the README.

Run from the repository root::

    python examples/generate_figures.py

Writes PNGs into ``docs/figures/`` and prints the result tables.  Everything is
produced from the seeded synthetic generator, so the output is identical on any
machine with the same numpy version -- if a number in the README disagrees with
what this prints, the README is wrong.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ekf_steering_angle import (  # noqa: E402
    EKFConfig, count_rate_estimate, fit_extrema_scale, make_drive,
    max_abs_error, motion_start_index, rmse, run_ekf, run_pipeline,
    scale_correction_report, tick_interval_estimate)
from ekf_steering_angle.estimators import TickIntervalConfig  # noqa: E402
from ekf_steering_angle.geometry import PIVOT  # noqa: E402

SEED = 7

# -- Palette ----------------------------------------------------------------
# Fixed assignment by entity, never by rank: a series keeps its colour in every
# figure.  Validated for colour-vision deficiency as a four-slot categorical
# set against a light surface (worst all-pairs CVD dE 9.2, normal-vision 16.3).
C_COUNT = "#2a78d6"      # slot 1, blue    -- count-rate estimator
C_INTERVAL = "#eb6834"   # slot 2, orange  -- tick-interval estimator
C_EKF = "#4a3aa7"        # slot 3, violet  -- EKF
C_EMA = "#1baf7a"        # slot 4, aqua    -- speed-adaptive EMA
C_TRUTH = "#101010"      # ink             -- ground truth (not a series slot)
C_FAIL = "#e34948"       # status/critical -- the "no ZUPT" failure case
C_CONTEXT = "#8a8a85"    # neutral         -- speed and other context traces

RC = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "grid.color": "#c9c9c4",
    "axes.edgecolor": "#b8b8b2",
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.dpi": 130,
}

UNIT = "encoded units"


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _display(path: Path) -> str:
    """Path relative to the repository root when it is inside it, else absolute."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _finish(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {_display(path)}")


# ===========================================================================
# Figure 1 -- what the generator produces
# ===========================================================================

def figure_synthetic_drive(drive, out: Path):
    t = drive.t
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.2), sharex=True)

    ax = axes[0]
    ax.plot(t, drive.angle_true, color=C_TRUTH, lw=1.2)
    ax.axhline(PIVOT, color=C_CONTEXT, ls=":", lw=0.8)
    ax.set_ylabel(f"steering angle\n({UNIT})")
    ax.set_title("Commanded ground truth  --  straight ahead = 90", loc="left")
    ax.annotate("straight ahead", xy=(t[-1], PIVOT), xytext=(-4, 4),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color=C_CONTEXT)
    _despine(ax)

    ax = axes[1]
    ax.plot(t, drive.speed, color=C_CONTEXT, lw=0.9, label="measured")
    ax.plot(t, drive.speed_true, color=C_TRUTH, lw=1.0, label="true")
    ax.axhline(2.0, color=C_COUNT, ls="--", lw=0.9)
    ax.annotate("2 m/s = 2 ticks/cycle: count-rate model's floor",
                xy=(t[-1], 2.0), xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=C_COUNT)
    ax.set_ylabel("speed (m/s)")
    ax.set_title("Vehicle speed", loc="left")
    ax.legend(loc="upper left", ncol=2)
    _despine(ax)

    ax = axes[2]
    window = 15
    d_left = np.full(t.size, np.nan)
    d_right = np.full(t.size, np.nan)
    d_left[window:] = (drive.count_left[window:] - drive.count_left[:-window]) / window
    d_right[window:] = (drive.count_right[window:] - drive.count_right[:-window]) / window
    ax.plot(t, d_left, color=C_COUNT, lw=1.0, label="left")
    ax.plot(t, d_right, color=C_INTERVAL, lw=1.0, label="right")
    ax.set_ylabel("ticks / cycle")
    ax.set_title("Encoder count rate  --  rolling delta over 15 cycles", loc="left")
    ax.legend(loc="upper left", ncol=2)
    _despine(ax)

    ax = axes[3]
    limit = drive.spec.max_interval_us
    left = np.where(drive.interval_left_us <= limit, drive.interval_left_us, np.nan)
    right = np.where(drive.interval_right_us <= limit, drive.interval_right_us, np.nan)
    ax.plot(t, left / 1000.0, color=C_COUNT, lw=1.0, label="left")
    ax.plot(t, right / 1000.0, color=C_INTERVAL, lw=1.0, label="right")
    ax.set_ylabel("tick interval (ms)")
    ax.set_xlabel("time (s)")
    ax.set_title("Tick interval  --  blank where the channel has gone stale", loc="left")
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, 40)
    _despine(ax)

    fig.suptitle("Synthetic wheel-encoder drive (seed 7)", fontsize=11,
                 fontweight="bold", x=0.02, ha="left")
    _finish(fig, out / "synthetic-drive.png")


# ===========================================================================
# Figure 2 -- the two estimators and their validity regions
# ===========================================================================

def figure_estimators(drive, result, out: Path):
    t = drive.t
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1.1]})

    for ax, (name, angle, valid, colour) in zip(
            axes[:2],
            [("Count-rate model", result.count_angle, result.count_raw.valid, C_COUNT),
             ("Tick-interval model", result.interval_angle,
              result.interval_raw.valid, C_INTERVAL)]):
        ax.plot(t, drive.angle_true, color=C_TRUTH, lw=1.2, label="ground truth")
        ax.plot(t, angle, color=colour, lw=0.9, label=name.lower())
        err = rmse(angle, drive.angle_true, result.moving)
        ax.set_ylabel(f"angle ({UNIT})")
        ax.set_title(f"{name}  --  valid on {100 * valid.mean():.0f} % of cycles, "
                     f"RMSE {err:.2f}", loc="left")
        ax.legend(loc="upper left", ncol=2)
        ax.set_ylim(20, 175)
        _despine(ax)

    ax = axes[2]
    ax.fill_between(t, 0, 1, where=result.count_raw.valid, color=C_COUNT,
                    alpha=0.75, lw=0, step="mid")
    ax.fill_between(t, 1.2, 2.2, where=result.interval_raw.valid,
                    color=C_INTERVAL, alpha=0.75, lw=0, step="mid")
    ax.set_yticks([0.5, 1.7])
    ax.set_yticklabels(["count-rate", "tick-interval"])
    ax.set_xlabel("time (s)")
    ax.set_title("Validity regions", loc="left")
    ax.grid(False)
    ax.set_ylim(-0.3, 2.5)
    _despine(ax)

    fig.suptitle("Two estimators of the same geometric quantity",
                 fontsize=11, fontweight="bold", x=0.02, ha="left")
    _finish(fig, out / "estimators.png")


# ===========================================================================
# Figure 3 -- the filters
# ===========================================================================

def figure_filters(drive, result, out: Path):
    t = drive.t
    truth = drive.angle_true
    m = result.moving

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.6]})

    ax = axes[0]
    ax.fill_between(t, result.ekf.angle - result.ekf.std,
                    result.ekf.angle + result.ekf.std,
                    color=C_EKF, alpha=0.18, lw=0)
    ax.plot(t, truth, color=C_TRUTH, lw=1.3, label="ground truth")
    ax.plot(t, result.ema.angle, color=C_EMA, lw=0.9,
            label=f"speed-adaptive EMA  (RMSE {rmse(result.ema.angle, truth, m):.2f})")
    ax.plot(t, result.ekf.angle, color=C_EKF, lw=1.1,
            label=f"EKF  (RMSE {rmse(result.ekf.angle, truth, m):.2f})")
    ax.set_ylabel(f"angle ({UNIT})")
    ax.set_title("Filtered estimate  --  continuous even where both estimators are blind."
                 "  Shaded band is the EKF's +-1 sigma", loc="left")
    ax.legend(loc="upper left")
    ax.set_ylim(20, 175)
    _despine(ax)

    ax = axes[1]
    ax.axhline(0, color=C_CONTEXT, lw=0.7)
    ax.plot(t, np.where(m, result.ema.angle - truth, np.nan), color=C_EMA, lw=0.8,
            label="EMA")
    ax.plot(t, np.where(m, result.ekf.angle - truth, np.nan), color=C_EKF, lw=0.8,
            label="EKF")
    ax.set_ylabel(f"error ({UNIT})")
    ax.set_xlabel("time (s)")
    ax.set_title("Error while moving", loc="left")
    ax.legend(loc="upper left", ncol=2)
    _despine(ax)

    fig.suptitle("Speed-adaptive EMA vs two-state EKF", fontsize=11,
                 fontweight="bold", x=0.02, ha="left")
    _finish(fig, out / "filters.png")


# ===========================================================================
# Figure 4 -- the ZUPT result
# ===========================================================================

def _stationary_segments(drive, min_s=2.0):
    still = drive.speed <= 0.3
    edges = np.diff(still.astype(int))
    starts = list(np.flatnonzero(edges == 1) + 1)
    stops = list(np.flatnonzero(edges == -1) + 1)
    if still[0]:
        starts.insert(0, 0)
    if still[-1]:
        stops.append(still.size)
    return [(a, b) for a, b in zip(starts, stops) if b - a >= int(min_s / drive.dt)]


def figure_zupt(drive, result, out: Path):
    t = drive.t
    truth = drive.angle_true
    with_zupt = result.ekf
    without = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                      EKFConfig(use_zupt=False))

    segments = _stationary_segments(drive)
    start, stop = max([s for s in segments if s[0] > 0],
                      key=lambda s: s[1] - s[0])
    lo = max(0, start - int(6.0 / drive.dt))
    hi = min(len(drive), stop + int(8.0 / drive.dt))
    view = slice(lo, hi)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.5]})

    ax = axes[0]
    ax.axvspan(t[start], t[stop], color=C_CONTEXT, alpha=0.16, lw=0)
    ax.plot(t[view], truth[view], color=C_TRUTH, lw=1.4, label="ground truth")
    ax.plot(t[view], without.angle[view], color=C_FAIL, lw=1.2, ls="--",
            label="EKF without ZUPT")
    ax.plot(t[view], with_zupt.angle[view], color=C_EKF, lw=1.2,
            label="EKF with ZUPT")

    peak = int(np.argmax(np.abs(without.angle[stop:hi] - truth[stop:hi]))) + stop
    ax.annotate(f"{abs(without.angle[peak] - truth[peak]):.1f} off, on a signal\n"
                f"that swings ~100",
                xy=(t[peak], without.angle[peak]), xytext=(14, -6),
                textcoords="offset points", fontsize=7.5, color=C_FAIL,
                arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.8))
    ax.annotate("vehicle stopped", xy=(0.5 * (t[start] + t[stop]), ax.get_ylim()[1]),
                xytext=(0, -12), textcoords="offset points", ha="center",
                va="top", fontsize=7.5, color="#6d6d68")
    ax.set_ylabel(f"angle ({UNIT})")
    ax.set_title("Coming out of a mid-drive stop", loc="left")
    ax.legend(loc="lower left", frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.9)
    _despine(ax)

    ax = axes[1]
    ax.axvspan(t[start], t[stop], color=C_CONTEXT, alpha=0.16, lw=0)
    ax.semilogy(t[view], np.sqrt(without.p_rate[view]), color=C_FAIL, lw=1.2,
                ls="--", label="without ZUPT")
    ax.semilogy(t[view], np.sqrt(with_zupt.p_rate[view]), color=C_EKF, lw=1.2,
                label="with ZUPT")
    ax.set_ylabel(f"rate uncertainty\n({UNIT}/s, log)")
    ax.set_xlabel("time (s)")
    ax.set_title("Nothing opposes the prediction step while parked", loc="left")
    ax.legend(loc="lower left", ncol=2)
    _despine(ax)

    fig.suptitle("Zero-velocity updates: the single most valuable line in the filter",
                 fontsize=11, fontweight="bold", x=0.02, ha="left")
    _finish(fig, out / "zupt.png")

    return with_zupt, without, (start, stop)


# ===========================================================================
# Figure 5 -- amplitude attenuation
# ===========================================================================

def figure_amplitude(drive, result, out: Path):
    truth = drive.angle_true
    start = motion_start_index(drive.speed, dt=drive.dt)
    t = drive.t[start:]
    ref = truth[start:]
    ekf = result.ekf.angle[start:]
    ema = result.ema.angle[start:]

    report = scale_correction_report(result.ekf.angle, truth, speed=drive.speed)
    corrected = report.global_scale * (ekf - PIVOT) + PIVOT
    idx = report.indices

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1),
                             gridspec_kw={"width_ratios": [2.3, 1]})

    ax = axes[0]
    ax.plot(t, ref, color=C_TRUTH, lw=1.3, label="ground truth")
    ax.plot(t, ekf, color=C_EKF, lw=1.0,
            label=f"EKF  (extrema RMSE {report.rmse_before:.2f})")
    ax.plot(t, corrected, color=C_EMA, lw=1.0, ls="--",
            label=f"EKF x {report.global_scale:.3f}  "
                  f"(extrema RMSE {report.rmse_after:.2f})")
    ax.scatter(t[report.maxima], ref[report.maxima], marker="^", s=34,
               color=C_TRUTH, zorder=5)
    ax.scatter(t[report.minima], ref[report.minima], marker="v", s=34,
               color=C_TRUTH, zorder=5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"angle ({UNIT})")
    ax.set_title(f"Amplitude correction at {idx.size} detected turning points",
                 loc="left")
    ax.legend(loc="lower left")
    _despine(ax)

    ax = axes[1]
    deviation = np.abs(ref[idx] - PIVOT)
    ema_report = scale_correction_report(result.ema.angle, truth,
                                         speed=drive.speed)
    ax.scatter(deviation, report.per_extremum_scale, s=42, color=C_EKF,
               label="EKF", zorder=4)
    ax.scatter(deviation, ema_report.per_extremum_scale, s=42, color=C_EMA,
               marker="s", label="EMA", zorder=4)
    ax.axhline(report.global_scale, color=C_EKF, ls="--", lw=1.0)
    ax.annotate(f"one global constant, {report.global_scale:.3f}",
                xy=(deviation.max(), report.global_scale), xytext=(-2, 5),
                textcoords="offset points", ha="right", fontsize=7.5,
                color=C_EKF)
    ax.axhline(1.0, color=C_CONTEXT, ls=":", lw=0.8)
    ax.set_xlabel(f"distance from centre ({UNIT})")
    ax.set_ylabel("scale this turn needed")
    ax.set_title("Every turn wants a different number", loc="left")
    ax.legend(loc="upper left")
    _despine(ax)

    fig.suptitle("Amplitude attenuation, and why one constant is a compromise",
                 fontsize=11, fontweight="bold", x=0.02, ha="left")
    _finish(fig, out / "amplitude.png")

    return report, ema_report


# ===========================================================================
# Numbers
# ===========================================================================

def print_tables(drive, result, zupt, amplitude):
    truth = drive.angle_true
    m = result.moving
    with_zupt, without, (stop_start, stop_end) = zupt
    report, ema_report = amplitude

    print("\n" + "=" * 74)
    print(f"Synthetic drive (seed {SEED}): {drive.duration:.0f} s, "
          f"{len(drive)} cycles at {1 / drive.dt:.0f} Hz")
    print(f"  steering swing        {truth.min():.0f} to {truth.max():.0f} "
          f"{UNIT} (pivot {PIVOT:.0f})")
    print(f"  speed                 0 to {drive.speed_true.max():.1f} m/s")
    print(f"  calibration scales    count {result.k_count:.4f}   "
          f"interval {result.k_interval:.4f}")
    print("=" * 74)

    print(f"\n{'estimator':<24}{'coverage':>10}{'RMSE':>9}{'max err':>10}")
    print("-" * 74)
    rows = [
        ("count-rate model", result.count_raw.coverage, result.count_angle),
        ("tick-interval model", result.interval_raw.coverage, result.interval_angle),
        ("speed-adaptive EMA", 1.0, result.ema.angle),
        ("two-state EKF", 1.0, result.ekf.angle),
    ]
    for name, coverage, angle in rows:
        print(f"{name:<24}{100 * coverage:>9.0f}%"
              f"{rmse(angle, truth, m):>9.2f}"
              f"{max_abs_error(angle, truth, m):>10.2f}")

    print(f"\n{'ZUPT':<40}{'with':>10}{'without':>12}")
    print("-" * 74)
    last = stop_end - 1
    window = slice(stop_end, min(stop_end + int(3.0 / drive.dt), len(drive)))
    settle = slice(stop_start + int(1.0 / drive.dt), stop_end)
    print(f"{'angle sigma at end of stop':<40}"
          f"{with_zupt.std[last]:>10.2f}{without.std[last]:>12.2f}")
    print(f"{'rate sigma at end of stop':<40}"
          f"{np.sqrt(with_zupt.p_rate[last]):>10.2f}"
          f"{np.sqrt(without.p_rate[last]):>12.2f}")
    print(f"{'drift while parked':<40}"
          f"{np.ptp(with_zupt.angle[settle]):>10.2f}"
          f"{np.ptp(without.angle[settle]):>12.2f}")
    print(f"{'max error, 3 s after the stop':<40}"
          f"{max_abs_error(with_zupt.angle[window], truth[window]):>10.2f}"
          f"{max_abs_error(without.angle[window], truth[window]):>12.2f}")
    print(f"{'RMSE over the whole drive':<40}"
          f"{rmse(with_zupt.angle, truth, m):>10.2f}"
          f"{rmse(without.angle, truth, m):>12.2f}"
          "   <- the aggregate hides it")

    print(f"\n{'amplitude at ' + str(report.indices.size) + ' turning points':<30}"
          f"{'scale':>9}{'RMSE before':>13}{'RMSE after':>12}{'spread':>9}")
    print("-" * 74)
    for name, rep in (("EKF", report), ("EMA", ema_report)):
        print(f"{name:<30}{rep.global_scale:>9.3f}{rep.rmse_before:>13.2f}"
              f"{rep.rmse_after:>12.2f}{rep.spread:>9.3f}")
    print(f"\n  per-turn ideal scales, EKF: "
          f"{np.array2string(report.per_extremum_scale, precision=3)}")
    print("  a single constant over-corrects some of those and under-corrects "
          "others.")

    interval_swapped = tick_interval_estimate(drive.interval_left_us,
                                              drive.interval_right_us,
                                              TickIntervalConfig(swap_inputs=True))
    interval_plain = tick_interval_estimate(drive.interval_left_us,
                                            drive.interval_right_us,
                                            TickIntervalConfig(swap_inputs=False))
    ok = interval_swapped.valid
    r_ok = np.corrcoef(interval_swapped.angle[ok] - PIVOT, truth[ok] - PIVOT)[0, 1]
    r_bad = np.corrcoef(interval_plain.angle[ok] - PIVOT, truth[ok] - PIVOT)[0, 1]
    print(f"\nTick-interval input swap: correlation with truth "
          f"{r_ok:+.3f} swapped, {r_bad:+.3f} unswapped")
    print("=" * 74)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    drive = make_drive(seed=args.seed)
    result = run_pipeline(drive)

    print(f"Generating figures into {_display(args.out)}/ ...")
    with plt.rc_context(RC):
        figure_synthetic_drive(drive, args.out)
        figure_estimators(drive, result, args.out)
        figure_filters(drive, result, args.out)
        zupt = figure_zupt(drive, result, args.out)
        amplitude = figure_amplitude(drive, result, args.out)

    print_tables(drive, result, zupt, amplitude)


if __name__ == "__main__":
    main()
