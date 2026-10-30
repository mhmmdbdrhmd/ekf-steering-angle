<h1 align="center">ekf-steering-angle</h1>
<p align="center"><i>Steering angle from wheel encoders alone</i></p>
<p align="center"><a href="https://github.com/mhmmdbdrhmd/ekf-steering-angle/actions"><img alt="tests" src="https://github.com/mhmmdbdrhmd/ekf-steering-angle/actions/workflows/tests.yml/badge.svg"></a> <img alt="Python" src="https://img.shields.io/badge/Python-3.9%20%E2%86%92%203.12-3776AB?style=flat-square&logo=python&logoColor=white"> <img alt="NumPy" src="https://img.shields.io/badge/NumPy-2.x%20ready-013243?style=flat-square&logo=numpy&logoColor=white"> <img alt="license" src="https://img.shields.io/badge/license-MIT-3FB950?style=flat-square"> <img alt="latency" src="https://img.shields.io/badge/latency-100%20ms%20causal-2DD4BF?style=flat-square"></p>

> A causal cascade that recovers drawbar steering angle from two wheel encoders — and is scored on **physical plausibility and latency**, not RMSE.

<details open>
<summary><b>Contents</b></summary>
<br>

- [Accuracy is not the objective](#accuracy-is-not-the-objective)
- [The method, and what is actually established](#the-method-and-what-is-actually-established)
- [Verify it in thirty seconds](#verify-it-in-thirty-seconds)
- [The problem](#the-problem)
- [The geometry](#the-geometry)
- [The synthetic drive](#the-synthetic-drive)
- [Two estimators, two validity regions](#two-estimators-two-validity-regions)
- [Calibration](#calibration)
- [The filters](#the-filters)
- [Zero-velocity updates](#zero-velocity-updates)
- [Amplitude attenuation](#amplitude-attenuation)
- [What this is, and what it is not](#what-this-is-and-what-it-is-not)
- [Repository layout](#repository-layout)
- [Usage](#usage)
- [Tests](#tests)
- [Author](#author)

</details>

---

Recover a continuous steering-angle signal on a vehicle that has **no steering
angle sensor**, using only the two wheel encoders already fitted for wheel-speed
and anti-lock purposes.

Two complementary estimators of the same geometric quantity, least-squares
scale calibration, and a two-state Kalman filter with Joseph-form covariance
updates and **zero-velocity updates**. Everything below is generated from a
seeded synthetic drive that ships with the repository.

---


## Accuracy is not the objective

The most important thing in this repository is a warning, so it goes first.

It is easy to build an estimator with an excellent RMSE that cannot be put on a
vehicle. Three constraints matter at least as much, and none of them appear in an
error norm:

| Constraint | Why it bites |
|---|---|
| **Physical feasibility** | A drawbar has mass and is dragged by a rolling vehicle. Its angular acceleration is bounded. An estimate demanding accelerations the linkage cannot produce is reporting motion that never happened — and controllers downstream differentiate that signal and act on it. |
| **Spectral content** | The true trajectory is band-limited. An estimate carrying more high-frequency power than the reference is manufacturing detail, whatever its RMSE. |
| **Latency** | A smoother that peeks ahead is not deployable at all. A causal one lagging half a second is deployable and useless — the vehicle has already turned. |

The trap is concrete. A wide moving average will often **beat a well-tuned Kalman
filter on RMSE** while producing angular accelerations an order of magnitude beyond
anything the machine can do — and, with a centred window, while quietly reading
samples from the future. Scoring on RMSE alone actively selects for that estimator.

So the objective is not "minimise RMSE". It is:

```
minimise    RMSE
subject to  accel_p99.9  <=  the reference signal's own
            hf_fraction  <=  the reference signal's own
            latency      <=  the deployment budget
```

`plausibility.evaluate()` reports all four together; `dominates()` compares two
estimators across the whole set. An infeasible estimate never dominates a feasible
one no matter how good its RMSE looks.

## The method, and what is actually established

The estimator is a causal cascade:

```
intervals -> validity -> causal Hampel -> speed-adaptive per-wheel KF
          -> geometry on CONDITIONED channels
          -> angle KF: ZUPT + manoeuvre-gated R + Huber + speed-scaled slew cap
          -> causal fixed-lag RTS smoother (bounded latency)
          -> frozen odd amplitude map
```

`run_cascade()` is that pipeline. `run_pipeline()` is an earlier, simpler
two-estimator variant kept for comparison; it is not the recommended path.

**What is established here.** The zero-velocity update is necessary, not optional —
without it the covariance inflates through a stop and the estimate walks away, and
the aggregate RMSE hides this completely (there is a test named after that fact).
The amplitude correction has to be amplitude-dependent: a single multiplier
over-corrects small deviations and under-corrects large ones. And the no-leakage
property is *proven* by a scramble test that asserts bit-identical output when the
reference is destroyed, plus leave-one-out on the calibration constants.

**Conditioning before the ratio is the architecture that works — but not for the
reason RMSE would tell you.** Filtering the already-computed angle runs into a wall:
the ratio has already amplified each channel's noise, so the signal reaching the
filter is low-SNR and every method trades jitter for lag. Filtering each wheel
channel *first*, while it is still a single smooth high-SNR signal, costs almost no
lag and preserves the peaks.

The catch, and the reason this repository leads with the constrained objective: the
win shows up almost entirely in **jitter and angular acceleration, at essentially
unchanged RMSE**. Whole-signal RMSE is dominated by the irreducible amplitude
attenuation, not by jitter, so it is close to blind to the difference. Score only
RMSE and you will conclude the architecture does not matter — and you will be wrong.

This is stated on the authority of extensive field iteration on a real vehicle, not
on this generator. **The synthetic benchmark here does not reproduce the effect**,
because its noise is independent per sample and offers nothing structured for
per-channel conditioning to exploit. Treat the generator as adequate for testing
ZUPT, the amplitude map and the leakage proofs, and *not* as an arbiter of the
input-domain versus angle-domain question. Fixing that is the most useful
contribution someone could make to this repository.

**Constants are derived from the data, not hard-coded.** They are absolute
magnitudes in microseconds and degrees, and they scale with encoder resolution,
wheel size and cycle rate — a value tuned on one vehicle silently mistunes the next.
Pin them once you have characterised your own machine.

## Verify it in thirty seconds

```bash
git clone https://github.com/mhmmdbdrhmd/ekf-steering-angle
cd ekf-steering-angle
pip install -e ".[dev]"

pytest -q                            # 78 passed
python examples/generate_figures.py  # every figure and every number below
```

No data files to download, no hardware, no reference sensor. The generator is
seeded, so the numbers printed on your machine are the numbers in this README.

![Zero-velocity updates](docs/figures/zupt.png)

**The headline, in one picture.** Both traces are the same filter on the same
data; the only difference is one pseudo-measurement applied while the vehicle is
stopped. Without it the estimate drifts 7.7 units away from the truth while
parked, then snaps 7.7 units past it at the first measurement after the stop —
on a signal whose entire range is about 100 units. Whole-drive RMSE for the two
filters: **2.61 versus 2.62.** The aggregate metric cannot see it.

---

## The problem

The vehicle needs to know its steering angle. It has no sensor for it, and
fitting one means a shaft, a linkage, a connector and a calibration procedure on
every unit built. What it does have is an incremental encoder on each tracked
wheel.

That is enough for *geometry*, if you are honest about what you get.

## The geometry

A vehicle turning about an instantaneous centre drives its two wheels at
different speeds. For track width `b` and turn radius `R`, the ratio of the two
wheel speeds is

```
r = v_left / v_right = (R + b/2) / (R - b/2)
```

`r` is the only thing two wheel encoders can tell you. It is a poor coordinate
on its own — it sits at 1 when straight, and its two turn directions are `r`
and `1/r`. The antisymmetric combination fixes that:

```
theta = pivot + gain * (r - 1/r)
```

zero-centred, odd, strictly monotonic, and to first order in `b/R`

```
r - 1/r  =  2b/R  +  O((b/R)^3)
```

so it is proportional to path curvature — which for a fixed wheelbase is
proportional to steering angle. That is the entire geometric content of the
method.

The output is reported in an **encoded unit** with `pivot = 90` meaning straight
ahead and `gain = 50`, rather than in physical degrees: converting to degrees
needs a wheelbase, a track width and a linkage model that a bolt-on estimator
does not have. One least-squares scalar maps the encoded unit onto whatever the
integrator's reference speaks. Numbers below are in encoded units.

## The synthetic drive

![The synthetic drive](docs/figures/synthetic-drive.png)

`make_drive(seed=7)` produces 117 s at 50 Hz: a stationary warm-up with the
steering held off-centre, a creep phase deliberately below the count-rate
model's validity floor, a full mid-drive stop, a working-speed section where
both estimators are valid, and a transport-speed section with reversals up to
~45 units/s. The commanded swing spans 45 to 146.

The generator models the things that actually break this method — integer count
quantisation, tick-timestamp capture jitter, wheel rolling-radius mismatch, and
steering-to-curvature saturation — rather than adding noise to a finished angle.
That matters, because it is what reproduces the two *opposite* noise scalings
the filter design turns on, instead of assuming them.

Ticks per metre and loop rate are chosen so that ticks-per-cycle is numerically
equal to speed in m/s, which puts the count-rate model's ~2 ticks/cycle floor at
exactly 2 m/s and keeps the validity discussion legible.

## Two estimators, two validity regions

The same formula, fed from two different observations of the same encoders:

| | count-rate model | tick-interval model |
|---|---|---|
| Input | cumulative tick counters | firmware tick interval |
| Aggregation | rolling delta over 15 cycles | none, per-cycle |
| Latency | ~7 cycles | 1 cycle |
| Blind when | below ~2 ticks/cycle | no tick within the timeout |
| Recovers after a stop | after a full window of motion | within one tick |
| Noise vs speed | **improves** with speed | **degrades** with speed |
| Relation to speed | proportional | **inverse** |

![The two estimators](docs/figures/estimators.png)

The **count-rate model** differences an integer counter, so its numerator is an
integer: with `N` cycles of window at `rate` ticks per cycle the relative error
is about `1 / (rate * N)`. Below roughly two ticks per cycle, quantisation is
larger than the signal and the estimate is worthless — hence the explicit floor,
and hence the blank first half of the top panel above.

The **tick-interval model** has no window at all, so it is valid the cycle after
a wheel starts turning again. Its cost is noise: a fixed timestamp capture
jitter is a larger fraction of a shorter interval, so it gets *worse* as the
vehicle speeds up, exactly opposite to the count-rate model.

Those opposite slopes are why the filter schedules the two measurement variances
in opposite directions, and they are the real content of "complementary". Note
what is *not* claimed: on this drive the count-rate model's validity region is a
strict subset of the tick-interval model's, so it contributes **no coverage at
all**. Its contribution is precision at speed. `tests/test_estimators.py`
asserts both halves of that.

### The sign trap

The tick-interval model's inputs must be **swapped** before they enter the
geometry, because an interval is inverse to speed: the faster wheel produces the
*shorter* interval.

```python
# right / left, not left / right
angle = wheel_signals_to_angle(interval_right, interval_left)
```

Get it wrong and the estimate is not degraded — it is **mirrored about the
pivot**, reporting every right turn as a left turn. Correlation with truth on
the synthetic drive: **+0.991 swapped, −0.991 unswapped.**

This survives every cheap sanity check. The shape is right, the magnitude is
right, the dynamics are right, and a least-squares scale calibration fits it
happily and returns a scale near unity, because the large pivot offset dominates
the fit. It shows up only as a *sign disagreement against the other estimator* —
which is precisely what having two estimators buys you, and precisely what a
single-estimator pipeline would have shipped.

## Calibration

Two different least-squares fits, for two different jobs, and the difference
between them matters:

- `fit_scale` — through the origin, `k = sum(m·r)/sum(m²)`. This is the
  calibration an integrator performs. On the synthetic drive it returns
  **0.9940** and **0.9917** for the two estimators.
- `fit_amplitude_scale` — fitted *about the pivot*, after the DC component is
  removed. This is the one that measures amplitude.

A signal whose swing is 40 % too small but whose pivot is correct still passes
the first fit with `k ≈ 1.00`, because the pivot dominates the sums. Reporting
only that number is how amplitude attenuation goes unnoticed;
`tests/test_calibration.py` pins the distinction.

## The filters

![EMA and EKF](docs/figures/filters.png)

**Speed-adaptive complementary filter** (the baseline). Blends the two
estimators with a weight that ramps in with speed, and smooths with a time
constant interpolated from 0.30 s at standstill to 0.05 s at speed — encoder
angle is noisiest when slow, and the vehicle's own steering dynamics are slowest
when slow, so heavy smoothing is free there. Below the speed gate it *holds*
rather than decaying toward a meaningless input.

**Two-state EKF.** State `[angle, angular rate]`, constant-velocity process
model, both estimators as direct angle measurements applied sequentially, with
speed-scheduled variances running in opposite directions as the physics
requires, and a Huber soft gate on the interval channel. The angle gets no
random walk of its own (`q_angle = 0`): a direct random walk on position lets
the filter believe the angle can move without the rate ever being non-zero, and
it is the most effective jitter injector available.

Every covariance update uses the **Joseph form**:

```
P = (I - KH) P (I - KH)^T + K R K^T
```

The shorter `P = (I - KH) P` is equivalent only at the exactly optimal gain.
This filter routinely runs extreme gains — a `1e8` variance sentinel to disable
a measurement, a near-zero ZUPT variance, covariance that has grown across a
stop — and the Joseph form stays symmetric and positive semi-definite at all of
them, for one extra product on a 2×2.

| estimator | coverage | RMSE | max error |
|---|--:|--:|--:|
| count-rate model | 48 % | 3.44 | 8.93 |
| tick-interval model | 78 % | 3.25 | 23.15 |
| speed-adaptive EMA | 100 % | 3.01 | 9.50 |
| **two-state EKF** | **100 %** | **2.61** | 9.67 |

Scored over moving cycles only. Including the stationary phases inflates every
row in the same direction — both estimators are blind there and any filter that
holds its last value scores perfectly.

## Zero-velocity updates

**This is the most valuable thing in the repository.**

While the vehicle is stopped, *no measurement of any kind reaches the filter* —
both estimators are blind by construction. The prediction step then runs
unopposed, and for a constant-velocity model the covariance grows without bound:
rate variance linearly in the number of stationary cycles, cross-covariance
quadratically, and **angle variance cubically**. A fifteen-second stop at 50 Hz
is 750 unopposed predictions.

When motion resumes, the first measurement arrives at a filter whose angle
variance dwarfs the measurement variance. The Kalman gain is effectively 1, so
the filter snaps onto a single noisy sample — and through the equally inflated
cross-covariance hands that sample's error to the rate state as a large spurious
slope. The estimate then ramps away from the truth and takes seconds to recover.
Every stop. On a machine that stops constantly.

The fix is one pseudo-measurement, `theta_dot = 0` with a small variance,
applied through `H = [0, 1]` whenever the vehicle is stationary:

| at the mid-drive stop | with ZUPT | without |
|---|--:|--:|
| angle sigma at end of stop | 1.02 | 66.24 |
| rate sigma at end of stop | 0.05 | 12.74 |
| drift while parked | 0.00 | 7.65 |
| max error, 3 s after the stop | 2.70 | 7.71 |
| RMSE over the whole drive | 2.61 | 2.62 |

A rate uncertainty of 12.7 units/s on a vehicle that is *parked* is not a tuning
nuisance; it is a statement the filter should never have been allowed to make.

**And look at the last row.** Over two minutes of driving the ZUPT is worth
0.01 RMSE, and nothing at all to the whole-drive worst case — which lives in the
fast reversals, not at the stops. Anyone tuning this filter on RMSE alone would
conclude the ZUPT is unnecessary, ship without it, and meet it in the field.
`tests/test_ekf.py::test_aggregate_metrics_hide_the_divergence` asserts exactly
that, so the trap stays documented rather than folklore.

Two honest qualifications:

- **The opening warm-up is the exception.** Leaving the *very first* stop the
  un-ZUPTed filter is marginally better: its enormous covariance lets it snap
  straight onto the first measurement, while the ZUPTed filter — correctly
  confident in a warm-start it has no reason to doubt — takes a moment longer to
  be talked out of it. There is a test for this too. It is a fair price for
  correct behaviour at every subsequent stop, where the un-ZUPTed filter has a
  non-zero rate state to run away with.
- **The ZUPT encodes a physical claim**: the steering angle cannot change while
  the vehicle is not moving. That is exactly true for a trailed or drawbar
  geometry, where the angle is kinematically driven by the motion itself. It is
  **not** true for a hydraulically steered axle that can be turned at standstill.
  For that case keep the ZUPT — the rate really is zero in the sense the filter
  means — but give `q_angle` a non-zero value so the angle uncertainty still
  grows during rest.

## Amplitude attenuation

![Amplitude](docs/figures/amplitude.png)

The filter tracks the shape well and under-shoots the turning extrema. Measuring
that means scoring only at the turning points: a whole-trace RMSE is dominated
by the long, well-tracked straight sections and hides the attenuation almost
entirely.

At the 7 detected turning points of the synthetic drive:

| | fitted scale | extrema RMSE before | after | spread (IQR) |
|---|--:|--:|--:|--:|
| EKF | 1.047 | 2.24 | 0.98 | 0.027 |
| EMA | 1.118 | 4.90 | 1.40 | 0.039 |

Two things worth taking from this.

**The dominant term is geometric, not dynamic.** The wheels observe path
*curvature*, and curvature saturates with steering angle — every real steering
geometry has a curvature gain that falls off as the angle grows. So a proxy that
is affine in curvature systematically under-reads large angles, before any
filter is involved. The synthetic generator models this explicitly
(`EncoderSpec.linkage_saturation`); set it to `inf` to study filter dynamics in
isolation.

**A single global constant is a compromise, and here is the evidence.** The
per-turn ideal scales for the EKF are

```
1.073  1.025  1.042  1.081  1.035  1.023  1.040
```

so whichever constant you pick, you are over-correcting some turns and
under-correcting others. This does not improve by refitting the constant: the
required correction genuinely varies, because it tracks how far from centre the
steering currently is. Fixing it properly means scheduling the correction on an
observable, or accepting the reduced swing and declaring it as the channel's
known characteristic. The right panel above is that argument in one scatter.

Note also that the EMA needs more correction than the EKF (1.118 vs 1.047).
The EMA has no rate state and can only lag; the constant-velocity EKF
*extrapolates* through a turning point, which partly cancels the geometric
under-read. How much attenuation you see is not a property of the problem alone
— it depends on what your filter believes about the motion.

---

## What this is, and what it is not

**Read this before quoting an accuracy number.**

This is a **redundancy and plausibility channel**, not a replacement for a
calibrated steering-angle sensor.

On field data the residual error was in the **~10 range on a signal swinging
roughly 40 to 150** in the same 90-centred convention used here — around 10 % of
full swing. That is entirely adequate for the jobs this channel is good at:
cross-checking a primary sensor, detecting an implausible reading, gating a
control mode, flagging a turn that should not be happening at the current speed.
It is **not** adequate for closed-loop steering control, for anything
safety-rated, or for any application where you would have specified a sensor
with a stated accuracy.

Three limits are structural, not tuning problems:

1. **A wheel radius mismatch is indistinguishable from a steering offset.** The
   method is a *ratio* of two wheel signals; tyre pressure, wear and load make
   the two rolling radii differ by a percent or two, and `d(theta)/d(r) ≈ 2·gain`
   near straight-ahead, so 1.5 % of mismatch is ~1.5 units of apparent steering
   offset present whether or not the vehicle is turning. No filter can remove
   it. The generator sets this non-zero by default so nothing here is
   demonstrated on unrealistically matched wheels.
2. **Wheel slip is unmodelled.** On loose ground the wheel-speed ratio stops
   being a clean function of path curvature. The synthetic generator does not
   model slip at all, which is one reason its numbers are optimistic.
3. **Both estimators are blind at standstill,** and no amount of filtering
   creates information that is not there. The ZUPT stops that from becoming a
   *divergence*; it does not turn it into an observation.

**The numbers in this README are from synthetic data.** They are better than
field results, because the generator contains no tyre slip, no terrain, no
suspension geometry, no encoder faults, and a steering-to-curvature relation
that is exactly the one the estimator assumes. Treat them as verifying that the
*method and the implementation are correct*, not as an accuracy claim.

The method itself was developed and validated against real recorded field data
from an instrumented vehicle. That data, its vehicle, and the resulting report
are covered by a non-disclosure agreement and appear nowhere in this repository
— which is why this is a clean-room re-implementation driven by a synthetic
generator rather than a publication of that work.

---

## Repository layout

```
src/ekf_steering_angle/
  geometry.py      the ratio relation, its inverse, and error propagation
  synth.py         seeded synthetic encoder streams -- the source of every number
  estimators.py    the two estimators and their validity regions
  calibration.py   least-squares scale fits
  ema.py           speed-adaptive complementary filter
  ekf.py           two-state Kalman filter, Joseph form, ZUPT
  amplitude.py     extrema detection and amplitude-scale analysis
  metrics.py       scoring helpers
  pipeline.py      all of the above, wired together
tests/             78 tests, asserting filter behaviour rather than snapshots
examples/
  generate_figures.py   regenerates every figure and prints every table
docs/figures/      the committed figures, all from the seeded generator
```

## Usage

```python
from ekf_steering_angle import make_drive, run_pipeline, rmse

drive = make_drive(seed=7)              # or your own encoder channels
result = run_pipeline(drive)

print(result.k_count, result.k_interval)             # calibration scales
print(rmse(result.ekf.angle, drive.angle_true, result.moving))
```

On real hardware, replace `make_drive` with anything exposing `count_left`,
`count_right`, `interval_left_us`, `interval_right_us`, `speed`, `t` and `dt`.
Calibration needs a reference for one drive only; after that the pipeline
consumes encoder channels alone, and the filter never sees a reference at any
point — including its warm-start, which is taken from the first valid
tick-interval sample.

## Tests

The suite asserts *behaviour*, not stored outputs:

- the tick-interval estimate is mirrored, not merely degraded, without the input
  swap, and reflecting it about the pivot recovers the good estimate exactly
- the Joseph form stays symmetric and positive semi-definite across nine
  combinations of absurd covariance and measurement variance
- ZUPT bounds the covariance, stops the drift while parked, and prevents the
  post-stop divergence — and, separately, that aggregate metrics hide all of it
- calibration scales converge near unity on synthetic data, and a
  through-the-origin fit is blind to a 40 % amplitude error
- the extrema detector rejects shallow wiggles and does not manufacture a
  turning point at the end of a recording that stops mid-turn
- the generator's tick stream integrates to the commanded distance

```bash
pytest -q
```

## Author

**Mohammad Badri Ahmadi** — embedded systems & on-device AI

**Need this adapted to your own machine or bus?** I take on contract work in embedded systems, CAN / J1939 / ISOBUS and on-device AI. [contact@biss-engineering.com](mailto:contact@biss-engineering.com) · [biss-engineering.com](https://biss-engineering.com)

MIT licensed — see [LICENSE](LICENSE).

<br><br>

<div align="center"><p align="center">
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <a href="mailto:contact@biss-engineering.com" style="text-decoration: none;" alt="Email">
        <img src="https://github.com/mhmmdbdrhmd/Data/blob/main/Icons/ICON%20_Black%20-%20GMail.png" width="6%" />
    </a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <a href="https://github.com/mhmmdbdrhmd" style="text-decoration: none;" alt="GitHub">
        <img src="https://github.com/mhmmdbdrhmd/Data/blob/main/Icons/ICON%20_Black-%20Github.png" width="6%" />
    </a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    <a href="https://www.linkedin.com/in/mohamad-badri-ahmadi-aa2a1a8a" style="text-decoration: none;" alt="LinkedIn">
        <img src="https://github.com/mhmmdbdrhmd/Data/blob/main/Icons/ICON%20_Black%20-%20Linkding.png" width="6%" />
    </a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://twitter.com/mhmmdbdrhmd" style="text-decoration: none;" alt="Twitter">
        <img src="https://github.com/mhmmdbdrhmd/Data/blob/main/Icons/ICON%20_Black%20-%20Twitter%20X.png" width="6%"/>
    </a>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://biss-engineering.com" style="text-decoration: none;" alt="Website">
        <img src="https://github.com/mhmmdbdrhmd/Data/blob/main/Icons/ICON%20_Black%20-%20Website.png" width="6%"/>
    </a>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
</p></div>

