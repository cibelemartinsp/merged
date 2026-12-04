"""
Quantify ON and OFF responses as a function of contrast, for PV vs SST.

The problem this solves: at stimulus offset the calcium trace is still
elevated and decaying from the ON response, so any raw peak measured in the
post-offset window is contaminated. Three estimators are provided:

  'local'  - subtract the mean of the pre-offset window (level correction only)
  'decay'  - fit an exponential to the pre-offset decay, extrapolate, subtract
             (level + slope correction; this is the main measure)
  'slope'  - sign of d(dF/F)/dt just after offset; positive = real OFF response
             (nearly assumption-free; use as the sanity check)

Plug your own loader into load_sessions(). Everything downstream operates on
plain numpy arrays, so it does not care where the traces came from.

Run directly to see it work on synthetic data:
    python on_off_contrast.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy import stats
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# windows (seconds, relative to the event named in the comment)
# --------------------------------------------------------------------------

@dataclass
class Windows:
    baseline: tuple = (-1.0, 0.0)      # rel. stimulus ONSET
    on: tuple = (0.05, 0.60)           # rel. stimulus ONSET  (transient)
    pre_offset: tuple = (-0.40, 0.0)   # rel. stimulus OFFSET (local baseline)
    off: tuple = (0.05, 0.60)          # rel. stimulus OFFSET
    slope: tuple = (0.05, 0.35)        # rel. stimulus OFFSET (for d/dt)


def _idx(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (t >= lo) & (t < hi)


# --------------------------------------------------------------------------
# single-trace quantification
# --------------------------------------------------------------------------

def _mono_exp(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def quantify_trace(trace, t, stim_on=0.0, stim_off=2.0, w: Windows = Windows()):
    """Quantify ON and OFF responses in one averaged trace.

    trace : 1-D array of dF/F
    t     : 1-D array of times (s), same length, 0 = stimulus onset
    stim_off : stimulus offset time (s), in the same frame as t

    Returns a dict with on_amp, off_local, off_decay, off_slope, decay_ok.
    """
    trace = np.asarray(trace, float)
    t = np.asarray(t, float)

    base = np.nanmean(trace[_idx(t, *np.add(w.baseline, stim_on))])
    on_amp = np.nanmax(trace[_idx(t, *np.add(w.on, stim_on))]) - base

    pre_m = _idx(t, *np.add(w.pre_offset, stim_off))
    off_m = _idx(t, *np.add(w.off, stim_off))
    pre_level = np.nanmean(trace[pre_m])

    # (1) local-baseline estimate
    off_local = np.nanmax(trace[off_m]) - pre_level

    # (2) decay-corrected estimate: fit the pre-offset decay, extrapolate
    off_decay, decay_ok = np.nan, False
    fit_m = _idx(t, stim_off - 1.0, stim_off)          # last 1 s of stimulus
    if fit_m.sum() >= 5:
        t_fit = t[fit_m] - t[fit_m][0]
        y_fit = trace[fit_m]
        try:
            p0 = [y_fit[0] - y_fit[-1], 0.7, y_fit[-1]]
            popt, _ = curve_fit(_mono_exp, t_fit, y_fit, p0=p0,
                                bounds=([-np.inf, 0.05, -np.inf],
                                        [np.inf, 10.0, np.inf]),
                                maxfev=5000)
            t_ext = t[off_m] - t[fit_m][0]
            predicted = _mono_exp(t_ext, *popt)
            off_decay = np.nanmax(trace[off_m] - predicted)
            decay_ok = True
        except (RuntimeError, ValueError):
            off_decay = off_local                       # fall back

    # (3) slope just after offset; positive => trace turns upward
    sl_m = _idx(t, *np.add(w.slope, stim_off))
    if sl_m.sum() >= 3:
        off_slope = np.polyfit(t[sl_m], trace[sl_m], 1)[0]
    else:
        off_slope = np.nan

    return dict(on_amp=on_amp, off_local=off_local, off_decay=off_decay,
                off_slope=off_slope, decay_ok=decay_ok, baseline=base)


# --------------------------------------------------------------------------
# aggregation across sessions
# --------------------------------------------------------------------------

def contrast_curve(traces, t, contrasts, stim_off=2.0, w: Windows = Windows()):
    """traces : (n_sessions, n_contrasts, n_timepoints)
       contrasts : (n_contrasts,)

    Returns dict of (n_contrasts,) means and SEMs across sessions, plus the
    per-session matrices for statistics.
    """
    traces = np.asarray(traces, float)
    n_sess, n_con, _ = traces.shape
    keys = ["on_amp", "off_local", "off_decay", "off_slope"]
    per_session = {k: np.full((n_sess, n_con), np.nan) for k in keys}

    for s in range(n_sess):
        for c in range(n_con):
            q = quantify_trace(traces[s, c], t, stim_off=stim_off, w=w)
            for k in keys:
                per_session[k][s, c] = q[k]

    out = {"contrasts": np.asarray(contrasts, float), "per_session": per_session}
    for k in keys:
        m = per_session[k]
        out[k] = np.nanmean(m, axis=0)
        out[k + "_sem"] = np.nanstd(m, axis=0) / np.sqrt(np.sum(~np.isnan(m), axis=0))
    return out


def contrast_slope_test(curve, key="off_decay"):
    """Does the response grow with contrast? Regress each session, then test
    the slopes against zero across sessions (session = unit of analysis)."""
    x = curve["contrasts"]
    m = curve["per_session"][key]
    slopes = []
    for row in m:
        ok = ~np.isnan(row)
        if ok.sum() >= 3:
            slopes.append(np.polyfit(x[ok], row[ok], 1)[0])
    slopes = np.array(slopes)
    tstat, p = stats.ttest_1samp(slopes, 0.0)
    return dict(slopes=slopes, mean_slope=float(np.mean(slopes)),
                t=float(tstat), p=float(p), n=len(slopes))


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------

def plot_on_off(curves, labels, key="off_decay", title=""):
    """curves : list of dicts from contrast_curve(); labels : list of str"""
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4),
                             sharey=True, squeeze=False)
    for ax, cur, lab in zip(axes[0], curves, labels):
        x = cur["contrasts"]
        ax.errorbar(x, cur["on_amp"], yerr=cur["on_amp_sem"],
                    marker="o", lw=2, capsize=3, label="ON", color="#2E5C8A")
        ax.errorbar(x, cur[key], yerr=cur[key + "_sem"],
                    marker="s", lw=2, capsize=3, label="OFF", color="#C05A2E")
        ax.axhline(0, color="0.6", lw=0.8, ls="--")
        ax.set_xlabel("contrast")
        ax.set_title(lab)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("response amplitude (dF/F)")
    axes[0][0].legend(frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# plug your data in here
# --------------------------------------------------------------------------

def load_sessions(nwb_paths, cell_type, contrasts, orientation=None):
    """Replace this with your own loader.

    Must return (traces, t) where
        traces : (n_sessions, n_contrasts, n_timepoints) session-mean dF/F
                 over responsive ROIs, aligned so t=0 is stimulus onset
        t      : (n_timepoints,) time vector in seconds
    """
    raise NotImplementedError("wire this up to your NWB reader")


# --------------------------------------------------------------------------
# synthetic demo so you can check the logic before using real data
# --------------------------------------------------------------------------

def _synthetic(n_sessions, contrasts, has_off, rng, fs=30.0,
               stim_on=0.0, stim_off=2.0, t0=-1.0, t1=4.0):
    t = np.arange(t0, t1, 1 / fs)
    traces = np.zeros((n_sessions, len(contrasts), len(t)))
    for s in range(n_sessions):
        for c, con in enumerate(contrasts):
            y = np.zeros_like(t)
            # ON: rise then decay, scaled by contrast
            m = t >= stim_on
            y[m] += con * 1.0 * (1 - np.exp(-(t[m] - stim_on) / 0.15)) \
                        * np.exp(-(t[m] - stim_on) / 1.8)
            if has_off:
                m2 = t >= stim_off
                y[m2] += con * 0.45 * (1 - np.exp(-(t[m2] - stim_off) / 0.12)) \
                             * np.exp(-(t[m2] - stim_off) / 0.9)
            y += rng.normal(0, 0.03, len(t))
            y += rng.normal(0, 0.08)           # session offset
            traces[s, c] = y
    return traces, t


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    contrasts = np.array([0.05, 0.19, 0.32, 0.46, 0.59, 0.73, 0.86, 1.00])

    pv_tr, t = _synthetic(25, contrasts, has_off=True, rng=rng)
    sst_tr, _ = _synthetic(19, contrasts, has_off=False, rng=rng)

    pv = contrast_curve(pv_tr, t, contrasts, stim_off=2.0)
    sst = contrast_curve(sst_tr, t, contrasts, stim_off=2.0)

    for name, cur in [("PV", pv), ("SST", sst)]:
        r = contrast_slope_test(cur, "off_decay")
        print(f"{name:4s} OFF vs contrast: slope={r['mean_slope']:+.3f} "
              f"t={r['t']:+.2f} p={r['p']:.2g} (n={r['n']} sessions)")
        frac_up = np.nanmean(cur["per_session"]["off_slope"] > 0)
        print(f"     fraction of session x contrast cells with upward "
              f"post-offset slope: {frac_up:.2f}")

    fig = plot_on_off([pv, sst], ["PV", "SST"], key="off_decay",
                      title="ON and OFF amplitude vs contrast")
    fig.savefig("on_off_vs_contrast.png", dpi=150)
    print("\nwrote on_off_vs_contrast.png")
