# -*- coding: utf-8 -*-
"""
scintiPulses — interactive graphical interface.

A Streamlit application to configure, run and inspect scintiPulses simulations
without writing code. Every run can be exported as a stand-alone Python script,
a JSON configuration, or the raw waveforms (CSV / NPZ).

Launch with one of:
    scintipulses-gui                      (after ``pip install scintiPulses[gui]``)
    python -m scintipulses.gui
    streamlit run scintipulses/app.py
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import inspect
import io
import json
import re
import secrets
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

def _load_core():
    """Load the simulation core that ships next to this file, so that the GUI never
    picks up a different (e.g. older, pip-installed) scintiPulses by accident."""
    import importlib.util
    name = "_scintipulses_gui_core"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name("scintiPulses.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


_core = _load_core()
simulate = _core.scintiPulses
birks_quenched_energy = _core.birks_quenched_energy
stopping_power_electron = _core.stopping_power_electron
tta_reservoir = _core.tta_reservoir

ASSETS = Path(__file__).resolve().with_name("assets")
LOGO = ASSETS / "logo.jpg"
ICON = ASSETS / "icon.png"
DOI_URL = "https://doi.org/10.1051/epjconf/202533810001"
REPO_URL = "https://github.com/RomainCoulon/scintiPulses/"
LIVE_LIMIT_S = 1.5    # auto re-run when the estimated cost is below this
LONG_RUN_S = 60.0     # ask for confirmation above this
MAX_SAMPLES = 50_000_000
MAX_PLOT_POINTS = 20_000


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("scintiPulses")
    except Exception:
        return "dev"


# =============================================================================
# Parameter registry
# =============================================================================
@dataclass(frozen=True)
class Param:
    """A numeric argument of scintiPulses(), shown in convenient display units."""
    key: str
    label: str
    default: float
    unit: str = ""
    scale: float = 1.0          # display value * scale = SI value
    step: float = 1.0
    fmt: str = "%g"
    min: float | None = 0.0
    max: float | None = None
    help: str = ""
    integer: bool = False


PARAMS = {p.key: p for p in [
    # --- Source & timing -----------------------------------------------------
    Param("tN", "Frame duration", 1.0, "µs", 1e-6, 0.1, min=1e-3,
          help="Total length of the simulated signal window."),
    Param("fS", "Sampling rate", 1000.0, "MS/s", 1e6, 100.0, min=1e-3,
          help="Sampling frequency of the time grid (one sample every 1/fS)."),
    Param("lambda_", "Count rate λ", 1e4, "s⁻¹", 1.0, 1000.0, min=1e-3,
          help="Mean rate of the Poisson process that draws the arrival times "
               "(only used when arrival times are random)."),
    # --- Scintillator ----------------------------------------------------------
    Param("nChannel", "Photodetector channels", 1, "", 1, 1, min=1, max=16, integer=True,
          help="Number of photodetectors sharing the scintillation light "
               "(e.g. 2 for a coincidence counter, 3 for a TDCR counter)."),
    Param("L", "Light yield", 5.11, "photons/keV", 1.0, 0.5,
          help="Mean number of prompt scintillation photons per keV of (quenched) deposited energy."),
    Param("F", "Fano factor", 1.0, "", 1.0, 0.1, min=0.01,
          help="F = 1: Poisson photon statistics. Otherwise the number of excited states follows "
               "a truncated Gaussian whose standard deviation is F × mean."),
    Param("tau1", "Prompt decay time τ₁", 4.6, "ns", 1e-9, 0.1, min=1e-3,
          help="Exponential decay time of the prompt fluorescence (S₁ → S₀)."),
    Param("tau2", "Delayed time constant τ₂", 120.0, "ns", 1e-9, 5.0, min=1e-3,
          help="Characteristic time of the delayed (TTA) component: decay time of the exponential, "
               "or reference time τ_d of the King–Voltz law (1+t/τ₂)^(−3/2), a shape parameter."),
    Param("kB", "Birks constant kB", 0.008, "cm/MeV", 1.0, 0.001, fmt="%.4f",
          help="Birks ionisation-quenching constant (prompt channel only; the TTA reservoir Ψ does not depend on it)."),
    Param("eta", "Delayed amplitude η", 0.1, "", 1.0, 0.01, fmt="%.3f",
          help="Delayed-fluorescence amplitude, as a fraction of the TTA reservoir Ψ(E): "
               "mean delayed photons = L × η × Ψ(E)."),
    Param("Sa", "Saturation stopping power Sₐ", 0.0, "keV/cm", 1.0, 100.0, fmt="%.1f",
          help="Stopping power at which triplet annihilation wins over first-order quenching, in "
               "φ_TTA(β) = 1 − ln(1+β)/β with β = S(E)/Sₐ. 0 gives the linear reservoir Ψ(E) = E; "
               "about 1667 keV/cm is literature-typical."),
    Param("p2", "Delayed fraction p₂", 0.1, "", 1.0, 0.01, max=1.0, fmt="%.3f",
          help="Delayed light emitted in addition to the prompt light, as a fraction of the prompt yield "
               "(double-exponential model, used when the TTA reservoir yield is off)."),
    Param("nE", "Integration points nE", 100, "", 1, 10, min=2, max=10_000, integer=True,
          help="Number of points used to discretise the Birks and TTA reservoir integrals."),
    # --- Photodetector ---------------------------------------------------------
    Param("rendQ", "Quantum efficiency", 25.0, "%", 0.01, 1.0, max=100.0,
          help="Probability that a scintillation photon yields a photoelectron."),
    Param("C", "Anode capacitance", 5.0, "pF", 1e-12, 0.5, min=1e-6,
          help="Capacitance of the photodetector anode (charge-to-voltage conversion)."),
    Param("G0", "Gain", 20.0, "× 10⁶", 1e6, 1.0,
          help="Multiplication gain of the PMT. A single photoelectron gives a pulse of peak G₀ × e / C."),
    Param("sigma_G", "Relative gain spread", 0.0, "", 1.0, 0.01,
          help="Relative standard deviation of the PMT gain (one draw per simulated frame)."),
    Param("tauS", "Charge spread time τ_S", 2.23, "ns", 1e-9, 0.1, min=1e-3,
          help="Standard deviation of the Gaussian single-photoelectron pulse."),
    Param("pA", "After-pulse probability", 1e-3, "per e⁻", 1.0, 1e-4, fmt="%.5f", max=1.0,
          help="Probability that a photoelectron produces an after-pulse (residual-gas ionisation)."),
    Param("tauA", "Mean after-pulse delay", 5.0, "µs", 1e-6, 0.5,
          help="Mean delay between a photoelectron and its after-pulse."),
    Param("sigmaA", "After-pulse delay spread", 1.0, "µs", 1e-6, 0.1, min=1e-6,
          help="Standard deviation of the after-pulse delay."),
    Param("fD", "Dark count rate", 1000.0, "s⁻¹", 1.0, 100.0, min=1e-9,
          help="Rate of thermionic (dark) single-electron pulses, per channel."),
    # --- Analog electronics ----------------------------------------------------
    Param("sigmaRMS", "Noise RMS", 10.0, "mV", 1e-3, 1.0,
          help="RMS amplitude of the Johnson–Nyquist white noise added to the anode signal. "
               "A charge-sensitive preamplifier integrates it together with the signal."),
    Param("G1", "Preamplifier charge gain G₁", 1.0, "", 1.0, 0.1, min=None,
          help="C / C_f: anode capacitance over feedback capacitance. "
               "Each photoelectron gives a step of G₁ × G₀ × e / C."),
    Param("tauRC", "Preamplifier decay τ_RC", 0.5, "µs", 1e-6, 0.1, min=1e-6,
          help="Discharge time constant R_f × C_f of the preamplifier feedback."),
    Param("G2", "Shaper gain G₂", 1.0, "", 1.0, 0.1, min=None),
    Param("tauCR", "Shaper τ_CR", 2.0, "µs", 1e-6, 0.1, min=1e-6,
          help="CR time constant of the fast amplifier (differentiator)."),
    Param("nCR", "Shaper order n", 1, "", 1, 1, min=1, max=8, integer=True,
          help="Number of cascaded CR stages."),
    # --- Digitizer -------------------------------------------------------------
    Param("fc", "Anti-aliasing cut-off", 400.0, "MHz", 1e6, 10.0, min=1e-3,
          help="Cut-off of the 4th-order Butterworth low-pass filter. Must stay below fS/2; "
               "about 0.4 × fS is a good choice."),
    Param("R", "Resolution", 10, "bits", 1, 1, min=2, max=24, integer=True,
          help="Number of ADC bits."),
    Param("Vs", "Input range ±", 0.5, "V", 1.0, 0.1, min=1e-6,
          help="The ADC codes the range [−Vs, +Vs] and saturates outside it."),
]}

FLAGS = {
    "quenching": (False, "Birks ionisation quenching",
                  "Reduce the prompt yield to the Birks-quenched energy (electron stopping power: Bethe + Joy–Luo)."),
    "TTA_yield": (False, "TTA reservoir yield Ψ(E)",
                  "On: delayed yield L·η·Ψ(E) from the triplet–triplet annihilation reservoir, independent of kB. "
                  "Off: fixed fraction p₂ of the prompt yield (double-exponential model)."),
    "TTA_kinetics": (False, "King–Voltz kinetics",
                     "On: diffusion-controlled arrival law, emission ∝ (1+t/τ₂)^(−3/2). "
                     "Off: plain exponential of decay time τ₂."),
    "afterPulses": (False, "After-pulses", "Add PMT after-pulses."),
    "darkNoise": (False, "Dark counts", "Add thermionic single-electron noise."),
    "electronicNoise": (False, "Thermal noise", "Add Gaussian white (Johnson–Nyquist) noise."),
    "pream": (False, "Charge preamplifier",
              "Integrate the anode charge in a charge-sensitive preamplifier (decay time τ_RC)."),
    "ampli": (False, "Shaper (CRⁿ)", "Filter the signal through a CRⁿ fast amplifier."),
    "digitization": (False, "Digitizer (ADC)", "Anti-aliasing filter, quantisation and saturation."),
}

# Argument order used for the generated script (mirrors the function signature groups)
CODE_GROUPS = [
    ("Source & timing", ["tN", "fS", "lambda_"]),
    ("Scintillator", ["nChannel", "L", "F", "tau1", "tau2", "quenching", "kB",
                      "TTA_yield", "TTA_kinetics", "eta", "Sa", "p2", "nE"]),
    ("Photodetector", ["rendQ", "C", "G0", "sigma_G", "I", "tauS", "afterPulses", "pA",
                       "tauA", "sigmaA", "darkNoise", "fD"]),
    ("Analog electronics", ["electronicNoise", "sigmaRMS", "pream", "G1", "tauRC",
                            "ampli", "G2", "tauCR", "nCR"]),
    ("Digitizer", ["digitization", "fc", "R", "Vs"]),
]

E_MODES = ["Fixed value(s)", "Gaussian", "Uniform", "Spectrum file"]
T_MODES = ["Fixed times", "Poisson process"]

OTHER_DEFAULTS = {
    "e_mode": "Fixed value(s)", "e_list": "10", "e_mu": 100.0, "e_sigma": 10.0,
    "e_lo": 1.0, "e_hi": 200.0, "e_n": 1000,
    "t_mode": "Fixed times", "t_list": "1",
    "seed_mode": "Fixed", "seed": 42,
    "live": True,
}

PRESETS = {
    "Single pulse — quick start": {},
    "Pulse train — Poisson arrivals": {
        "t_mode": "Poisson process", "lambda_": 1e6, "tN": 10.0, "fS": 500.0,
        "e_mode": "Uniform", "e_lo": 5.0, "e_hi": 50.0,
    },
    "Three-PMT TDCR counter — 2 keV event": {
        "nChannel": 3, "tN": 0.1, "e_list": "2", "t_list": "5", "L": 8.0,
    },
    "Shaped pulse — preamplifier + CR² shaper": {
        "tN": 5.0, "fS": 500.0, "t_list": "100", "pream": True, "tauRC": 50.0,
        "ampli": True, "tauCR": 0.2, "nCR": 2,
    },
    "TTA model — King–Voltz kinetics + saturating reservoir": {
        "TTA_yield": True, "TTA_kinetics": True, "Sa": 1667.0, "tN": 2.0, "e_list": "5",
    },
}

# Signal-chain stages: (key, short name, long name, domain, enabling flag)
STAGES = [
    ("v0", "Light emission", "Ideal illumination function", "count", None),
    ("v1", "Photon statistics", "Photoelectrons (shot noise)", "count", None),
    ("v2", "After-pulses", "With after-pulses", "count", "afterPulses"),
    ("v3", "Dark counts", "With dark counts", "count", "darkNoise"),
    ("v4", "PMT anode", "PMT anode voltage", "volt", None),
    ("v5", "Thermal noise", "With thermal noise", "volt", "electronicNoise"),
    ("v6", "Preamp", "Charge preamplifier output", "volt", "pream"),
    ("v7", "Shaper CRⁿ", "Shaper output", "volt", "ampli"),
    ("v8", "ADC", "Digitized signal", "volt", "digitization"),
]
STAGE_INFO = {s[0]: s for s in STAGES}

# Validated categorical palette (fixed slot order; light / dark steps).
PALETTE_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
PALETTE_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]


def _skey(name: str) -> str:
    return f"p_{name}" if (name in PARAMS or name in FLAGS or name == "I") else name


def default_state() -> dict:
    state = {f"p_{k}": (int(p.default) if p.integer else float(p.default)) for k, p in PARAMS.items()}
    state.update({f"p_{k}": v[0] for k, v in FLAGS.items()})
    state["p_I"] = -1
    state.update(OTHER_DEFAULTS)
    return state


def _coerce(key: str, value):
    name = key[2:] if key.startswith("p_") else key
    if name in PARAMS:
        return int(round(value)) if PARAMS[name].integer else float(value)
    if name in FLAGS:
        return bool(value)
    if key == "p_I":
        return -1 if value < 0 else 1
    if key in ("e_mu", "e_sigma", "e_lo", "e_hi"):
        return float(value)
    if key in ("e_n", "seed"):
        return int(value)
    return value


def apply_values(values: dict, reset: bool = True) -> None:
    if reset:
        for k, v in default_state().items():
            st.session_state[k] = v
    for k, v in values.items():
        key = _skey(k)
        st.session_state[key] = _coerce(key, v)


# --- callbacks ----------------------------------------------------------------
def _on_preset() -> None:
    apply_values(PRESETS[st.session_state["preset"]])


def _on_reset() -> None:
    apply_values(PRESETS.get(st.session_state.get("preset"), {}))


def _on_new_seed() -> None:
    st.session_state["seed"] = secrets.randbelow(1_000_000)
    st.session_state["seed_mode"] = "Fixed"


def _on_spectrum_upload() -> None:
    up = st.session_state.get("e_file")
    if up is None:
        return
    data = up.getvalue()
    try:
        arr, delim = load_spectrum(data)
    except ValueError as exc:
        st.session_state["spectrum"] = None
        st.session_state["spectrum_error"] = str(exc)
        return
    st.session_state["spectrum"] = {
        "name": up.name, "values": arr, "delimiter": delim,
        "sha1": hashlib.sha1(data).hexdigest()[:12],
    }
    st.session_state["spectrum_error"] = None


def _on_config_upload() -> None:
    up = st.session_state.get("cfg_file")
    if up is None:
        return
    try:
        cfg = json.loads(up.getvalue().decode("utf-8"))
        values = {}
        for name, si in cfg.get("parameters", {}).items():
            if name in PARAMS:
                values[name] = _clean(si / PARAMS[name].scale)
            elif name in FLAGS or name == "I":
                values[name] = si
        e = cfg.get("energy", {})
        values["e_mode"] = e.get("mode", "Fixed value(s)")
        if e.get("mode") == "Fixed value(s)":
            values["e_list"] = ", ".join(f"{x:g}" for x in e.get("values_keV", [10]))
        elif e.get("mode") == "Gaussian":
            values.update(e_mu=e["mean_keV"], e_sigma=e["sigma_keV"], e_n=e["samples"])
        elif e.get("mode") == "Uniform":
            values.update(e_lo=e["low_keV"], e_hi=e["high_keV"], e_n=e["samples"])
        tm = cfg.get("arrival_times", {})
        values["t_mode"] = tm.get("mode", "Fixed times")
        if tm.get("mode") == "Fixed times":
            values["t_list"] = ", ".join(f"{x * 1e9:g}" for x in tm.get("times_s", [1e-9]))
        if cfg.get("seed") is not None:
            values.update(seed=cfg["seed"], seed_mode="Fixed")
        apply_values(values)
        st.session_state["cfg_msg"] = ("success", f"Loaded configuration from {up.name}.")
    except Exception as exc:  # noqa: BLE001 - surface any problem to the user
        st.session_state["cfg_msg"] = ("error", f"Could not read {up.name}: {exc}")


# =============================================================================
# Helpers
# =============================================================================
def _clean(x: float) -> float:
    return float(f"{x:.12g}")


def parse_numbers(text: str) -> list:
    tokens = [t for t in re.split(r"[,\s;]+", text.strip()) if t]
    if not tokens:
        raise ValueError("enter at least one number")
    try:
        return [float(t) for t in tokens]
    except ValueError:
        bad = next(t for t in tokens if not _is_float(t))
        raise ValueError(f"“{bad}” is not a number") from None


def _is_float(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


def load_spectrum(data: bytes):
    head = data[:4096]
    delim = ";" if b";" in head else ("," if b"," in head else None)
    arr = np.genfromtxt(io.BytesIO(data), delimiter=delim, usecols=0, dtype=float)
    arr = np.atleast_1d(arr)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("no numeric values found in the first column")
    if np.any(arr < 0):
        raise ValueError("energies must be non-negative")
    return arr, delim


def fmt_si(x: float, unit: str, digits: int = 3) -> str:
    if x == 0 or not np.isfinite(x):
        return f"0 {unit}"
    prefixes = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"),
                (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")]
    ax = abs(x)
    for f, p in prefixes:
        if ax >= f * 0.9995:
            return f"{x / f:.{digits}g} {p}{unit}"
    return f"{x:.{digits}g} {unit}"


def fmt_duration(s: float) -> str:
    if s < 1:
        return f"{s * 1e3:.0f} ms"
    if s < 120:
        return f"{s:.1f} s"
    return f"{s / 60:.1f} min"


def time_unit(t_max: float):
    if t_max <= 2e-6:
        return 1e-9, "ns"
    if t_max <= 2e-3:
        return 1e-6, "µs"
    return 1e-3, "ms"


def decimate(x: np.ndarray, y: np.ndarray, max_points: int = MAX_PLOT_POINTS):
    """Min/max envelope decimation: keeps every peak visible with few points."""
    n = len(y)
    if n <= max_points:
        return x, y
    buckets = max_points // 2
    size = n // buckets
    m = buckets * size
    yy = y[:m].reshape(buckets, size)
    xx = x[:m].reshape(buckets, size)
    rows = np.arange(buckets)
    imin, imax = yy.argmin(axis=1), yy.argmax(axis=1)
    first, second = np.minimum(imin, imax), np.maximum(imin, imax)
    xo = np.column_stack([xx[rows, first], xx[rows, second]]).ravel()
    yo = np.column_stack([yy[rows, first], yy[rows, second]]).ravel()
    return xo, yo


def _stretch(fn, *args, **kwargs):
    """Call a Streamlit element full-width across Streamlit versions."""
    params = inspect.signature(fn).parameters
    if "width" in params and fn is not st.image:
        kwargs.setdefault("width", "stretch")
    elif "use_container_width" in params:
        kwargs.setdefault("use_container_width", True)
    return fn(*args, **kwargs)


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def palette() -> list:
    return PALETTE_DARK if is_dark() else PALETTE_LIGHT


def stage_color(key: str) -> str:
    domain_keys = [s[0] for s in STAGES if s[3] == STAGE_INFO[key][3]]
    return palette()[domain_keys.index(key) % len(palette())]


PLOT_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "svg", "filename": "scintipulses"},
}


def show_fig(fig: go.Figure) -> None:
    _stretch(st.plotly_chart, fig, config=PLOT_CONFIG, theme="streamlit")


def style_fig(fig: go.Figure, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=48 if legend else 28, b=8),
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif'),
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikedash="dot")
    return fig


# =============================================================================
# Building the run specification from the widgets
# =============================================================================
def current_kwargs() -> dict:
    ss = st.session_state
    kw = {}
    for name, p in PARAMS.items():
        v = ss[f"p_{name}"]
        kw[name] = int(v) if p.integer else _clean(float(v) * p.scale)
    for name in FLAGS:
        kw[name] = bool(ss[f"p_{name}"])
    kw["I"] = int(ss["p_I"])
    return kw


def energy_spec(errors: list) -> dict:
    ss = st.session_state
    mode = ss["e_mode"]
    if mode == "Fixed value(s)":
        try:
            vals = parse_numbers(ss["e_list"])
        except ValueError as exc:
            errors.append(f"Deposited energy: {exc}.")
            return {"mode": mode, "values_keV": [], "n": 0}
        if any(v < 0 for v in vals):
            errors.append("Deposited energies must be non-negative.")
        return {"mode": mode, "values_keV": vals, "n": len(vals)}
    if mode == "Gaussian":
        if ss["e_sigma"] < 0:
            errors.append("Energy standard deviation must be ≥ 0.")
        return {"mode": mode, "mean_keV": ss["e_mu"], "sigma_keV": ss["e_sigma"],
                "samples": ss["e_n"], "n": ss["e_n"]}
    if mode == "Uniform":
        if ss["e_hi"] <= ss["e_lo"]:
            errors.append("Uniform energy range: the upper bound must exceed the lower bound.")
        return {"mode": mode, "low_keV": ss["e_lo"], "high_keV": ss["e_hi"],
                "samples": ss["e_n"], "n": ss["e_n"]}
    spec = ss.get("spectrum")
    if not spec:
        errors.append("Upload a spectrum file (one energy in keV per line) or choose another energy mode.")
        return {"mode": mode, "n": 0}
    return {"mode": mode, "file": spec["name"], "sha1": spec["sha1"],
            "delimiter": spec["delimiter"], "n": int(spec["values"].size)}


def timing_spec(kw: dict, errors: list, notes: list) -> dict:
    ss = st.session_state
    if ss["t_mode"] == "Poisson process":
        return {"mode": "Poisson process"}
    try:
        times_ns = parse_numbers(ss["t_list"])
    except ValueError as exc:
        errors.append(f"Arrival times: {exc}.")
        return {"mode": "Fixed times", "times_s": []}
    times = [_clean(t * 1e-9) for t in times_ns]
    if any(t < 0 for t in times):
        errors.append("Arrival times must be non-negative.")
    outside = [t for t in times if t > kw["tN"]]
    if outside:
        notes.append(f"{len(outside)} arrival time(s) fall after the end of the frame and will be ignored.")
    if not [t for t in times if 0 <= t <= kw["tN"]]:
        errors.append("No arrival time falls inside the simulated frame.")
    return {"mode": "Fixed times", "times_s": times}


def make_energies(espec: dict) -> np.ndarray:
    """Draw the energy vector. Must be called right after seeding np.random,
    with exactly the same calls as the generated script."""
    mode = espec["mode"]
    if mode == "Fixed value(s)":
        return np.asarray(espec["values_keV"], dtype=float)
    if mode == "Gaussian":
        return np.clip(np.random.normal(espec["mean_keV"], espec["sigma_keV"], espec["samples"]), 0, None)
    if mode == "Uniform":
        return np.random.uniform(espec["low_keV"], espec["high_keV"], espec["samples"])
    return np.asarray(st.session_state["spectrum"]["values"], dtype=float)


def validate(kw: dict, errors: list, notes: list) -> None:
    n = int(np.ceil(kw["tN"] * kw["fS"]))
    dt = 1 / kw["fS"]
    if n > MAX_SAMPLES:
        errors.append(f"The frame has {n:,} samples (limit {MAX_SAMPLES:,}). "
                      "Shorten the frame or lower the sampling rate.")
    elif n > 2_000_000:
        notes.append(f"Large frame ({n:,} samples): plots are decimated and exports may be big.")
    if n < 10:
        errors.append("The frame is shorter than 10 samples. Increase the duration or the sampling rate.")
    if kw["digitization"] and kw["fc"] >= kw["fS"] / 2:
        errors.append(f"The anti-aliasing cut-off ({fmt_si(kw['fc'], 'Hz')}) must be below the "
                      f"Nyquist frequency fS/2 = {fmt_si(kw['fS'] / 2, 'Hz')}.")
    if kw["tau1"] < dt:
        notes.append("τ₁ is shorter than the sampling period: the prompt decay is under-resolved.")
    if kw["tauS"] < dt / 2:
        notes.append("τ_S is shorter than half a sample: single-electron pulses are not resolved.")


def estimate_cost(kw: dict, espec: dict, tspec: dict) -> dict:
    """Rough run-time estimate, calibrated on the reference implementation."""
    n = max(int(np.ceil(kw["tN"] * kw["fS"])), 1)
    if tspec["mode"] == "Poisson process":
        n_ev = kw["lambda_"] * kw["tN"]
        iters = n_ev * n                                   # avg (n - flag) per loop, 2 loops
    else:
        inside = [t for t in tspec.get("times_s", []) if 0 <= t <= kw["tN"]]
        n_ev = len(inside)
        iters = sum(2 * (n - t * kw["fS"]) for t in inside)
    seconds = 8e-6 * iters * (1 + 0.1 * (kw["nChannel"] - 1))
    n_y = max(espec.get("n", 0), n_ev)
    seconds += 3.5e-6 * n_y * kw["nE"] * (int(kw["quenching"]) + int(kw["TTA_yield"] and kw["Sa"] > 0))
    seconds += 1.2e-6 * n * kw["nChannel"] * int(kw["ampli"]) * kw["nCR"]   # CR stages: Python loop
    seconds += 2e-8 * n * kw["nChannel"] * int(kw["pream"])                 # charge preamp: vectorised
    if kw["afterPulses"]:
        seconds += 1e-6 * n * kw["nChannel"] + 2e-4 * min(n * kw["nChannel"], n_ev * 50)
    return {"samples": n, "events": n_ev, "seconds": seconds + 0.01}


def run_signature(kw, espec, tspec, seed_fixed, seed) -> str:
    return json.dumps({"kw": kw, "e": espec, "t": tspec,
                       "seed": seed if seed_fixed else "random"}, sort_keys=True, default=str)


def run_simulation(kw: dict, espec: dict, tspec: dict, seed: int) -> dict:
    np.random.seed(seed)
    Y = make_energies(espec)
    arrival = tspec["times_s"] if tspec["mode"] == "Fixed times" else False
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = simulate(list(Y), arrival_times=arrival, **kw)
    runtime = time.perf_counter() - t0
    t, v0, *vs, y0, y1 = out
    stages = {"v0": np.asarray(v0, dtype=float)}
    for i, v in enumerate(vs, start=1):
        stages[f"v{i}"] = np.atleast_2d(np.asarray(v, dtype=float))
    return {"t": np.asarray(t), "stages": stages, "y0": np.asarray(y0), "y1": np.asarray(y1),
            "kw": kw, "espec": espec, "tspec": tspec, "seed": seed, "runtime": runtime,
            "when": _dt.datetime.now().isoformat(timespec="seconds"),
            "id": secrets.token_hex(4)}


def enabled_stages(kw: dict) -> list:
    return [s[0] for s in STAGES if s[4] is None or kw.get(s[4])]


# =============================================================================
# Export helpers
# =============================================================================
def _py(v) -> str:
    if isinstance(v, bool):
        return repr(v)
    if isinstance(v, int):
        return str(v)
    return f"{v:.12g}"


def config_dict(kw, espec, tspec, seed) -> dict:
    e = {k: v for k, v in espec.items() if k != "n"}
    return {
        "generator": f"scintiPulses GUI {_version()}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "energy": e,
        "arrival_times": tspec,
        "parameters": {k: kw[k] for _, keys in CODE_GROUPS for k in keys},
    }


def python_script(kw, espec, tspec, seed) -> str:
    lines = [
        '"""Simulation exported from the scintiPulses GUI on '
        f'{_dt.date.today().isoformat()}."""',
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "from scintipulses.scintiPulses import scintiPulses",
        "",
        f"np.random.seed({seed})  # same seed => same random draws as in the GUI",
        "",
        "# Deposited energies (keV)",
    ]
    mode = espec["mode"]
    if mode == "Fixed value(s)":
        lines.append(f"Y = [{', '.join(_py(float(x)) for x in espec['values_keV'])}]")
    elif mode == "Gaussian":
        lines.append(f"Y = np.clip(np.random.normal({_py(espec['mean_keV'])}, "
                     f"{_py(espec['sigma_keV'])}, {espec['samples']}), 0, None)")
    elif mode == "Uniform":
        lines.append(f"Y = np.random.uniform({_py(espec['low_keV'])}, {_py(espec['high_keV'])}, "
                     f"{espec['samples']})")
    else:
        lines += [f"Y = np.genfromtxt({espec['file']!r}, delimiter={espec['delimiter']!r}, usecols=0)",
                  "Y = Y[np.isfinite(Y)]"]
    lines += ["", "# Arrival times (s); False => Poisson process at rate lambda_"]
    if tspec["mode"] == "Fixed times":
        lines.append(f"arrival_times = [{', '.join(_py(x) for x in tspec['times_s'])}]")
    else:
        lines.append("arrival_times = False")
    lines += ["", "t, v0, v1, v2, v3, v4, v5, v6, v7, v8, y0, y1 = scintiPulses(",
              "    list(Y),", "    arrival_times=arrival_times,"]
    for group, keys in CODE_GROUPS:
        lines.append(f"    # {group}")
        for k in keys:
            lines.append(f"    {k}={_py(kw[k])},")
    lines += [")", "", "plt.figure(figsize=(8, 3))",
              f"plt.plot(t, np.atleast_2d({final_stage(kw)}).T, lw=1)  # one line per channel", 'plt.xlabel("t (s)")',
              'plt.ylabel("v (V)")', "plt.grid(True)", "plt.tight_layout()", "plt.show()", ""]
    return "\n".join(lines)


def final_stage(kw: dict) -> str:
    return [k for k in enabled_stages(kw) if STAGE_INFO[k][3] == "volt"][-1]


def waveforms_csv(res: dict) -> bytes:
    t = res["t"]
    cols, names = [t], ["t_s"]
    for key, arr in res["stages"].items():
        if arr.ndim == 1:
            cols.append(arr)
            names.append(key)
        else:
            for c in range(arr.shape[0]):
                cols.append(arr[c])
                names.append(key if arr.shape[0] == 1 else f"{key}_ch{c + 1}")
    buf = io.StringIO()
    np.savetxt(buf, np.column_stack(cols), delimiter=",", header=",".join(names),
               comments="", fmt="%.9g")
    return buf.getvalue().encode("utf-8")


def waveforms_npz(res: dict) -> bytes:
    buf = io.BytesIO()
    arrays = {"t": res["t"], "y0": res["y0"], "y1": res["y1"]}
    for key, arr in res["stages"].items():
        arrays[key] = arr if arr.ndim == 1 or arr.shape[0] > 1 else arr[0]
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


# =============================================================================
# Physics preview (analytic, no stochastic run)
# =============================================================================
@st.cache_data(show_spinner=False)
def yield_curves(kB, eta, Sa, nE, L, p2, quenching, TTA_yield):
    E = np.logspace(0, np.log10(2000), 40)
    dedx = np.array([stopping_power_electron(e * 1e3) for e in E])
    qf = np.array([birks_quenched_energy(e, kB, nE) / e for e in E]) if quenching else np.ones_like(E)
    if TTA_yield:
        dly = L * eta * np.array([tta_reservoir(e, Sa, nE) / e for e in E])
    else:
        dly = p2 * L * qf
    return E, dedx, qf, dly


@st.cache_data(show_spinner=False)
def mean_yields(E, kw_items):
    kw = dict(kw_items)
    Eq = birks_quenched_energy(E, kw["kB"], kw["nE"]) if kw["quenching"] else E
    n_prompt = Eq * kw["L"]
    if kw["TTA_yield"]:
        n_delayed = kw["L"] * kw["eta"] * tta_reservoir(E, kw["Sa"], kw["nE"])
    else:
        n_delayed = kw["p2"] * n_prompt
    return Eq, n_prompt, n_delayed


# =============================================================================
# Page
# =============================================================================
def _page_icon():
    try:
        from PIL import Image
        return Image.open(ICON)
    except Exception:
        return ":material/ssid_chart:"


st.set_page_config(
    page_title="scintiPulses",
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": REPO_URL,
        "Report a bug": REPO_URL + "issues",
        "About": f"**scintiPulses {_version()}** — realistic simulation of scintillation detector "
                 f"signals. BIPM. [Reference]({DOI_URL})",
    },
)

st.markdown(
    """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem;}
  [data-testid="stSidebar"] [data-testid="stExpander"] details summary p {font-weight: 600;}
  .sp-title {font-size: 1.9rem; font-weight: 700; line-height: 1.15; margin: 0;}
  .sp-title span {background: linear-gradient(90deg, #257de0, #00b894 70%, #5bd97a);
                  -webkit-background-clip: text; background-clip: text; color: transparent;}
  .sp-sub {opacity: .72; margin: .25rem 0 0 0; font-size: .98rem;}
  .sp-chain {display: flex; flex-wrap: wrap; align-items: center; gap: .3rem; margin: .9rem 0 .35rem 0;}
  .sp-chip {border: 1px solid rgba(127,127,127,.35); border-radius: 999px; padding: .18rem .7rem;
            font-size: .82rem; white-space: nowrap;}
  .sp-chip.on {border-color: rgba(37,125,224,.65);
               background: linear-gradient(90deg, rgba(37,125,224,.14), rgba(0,184,148,.14));
               font-weight: 600;}
  .sp-chip.off {opacity: .45; border-style: dashed;}
  .sp-arrow {opacity: .4; font-size: .8rem;}
  .sp-muted {opacity: .65; font-size: .85rem;}
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-size: .86rem;}
  @media (min-width: 900px) {
    section[data-testid="stSidebar"]:is([aria-expanded="true"], [data-collapsed="false"]) {min-width: 370px;}
  }
</style>
""",
    unsafe_allow_html=True,
)

for _k, _v in default_state().items():
    if _k not in st.session_state:
        st.session_state[_k] = _v
st.session_state.setdefault("preset", next(iter(PRESETS)))


def number(name: str, disabled: bool = False, container=st) -> None:
    p = PARAMS[name]
    label = f"{p.label} ({p.unit})" if p.unit else p.label
    if p.integer:
        container.number_input(
            label, key=f"p_{name}", step=int(p.step), format="%d", help=p.help or None,
            min_value=None if p.min is None else int(p.min),
            max_value=None if p.max is None else int(p.max), disabled=disabled)
    else:
        container.number_input(
            label, key=f"p_{name}", step=float(p.step), format=p.fmt, help=p.help or None,
            min_value=None if p.min is None else float(p.min),
            max_value=None if p.max is None else float(p.max), disabled=disabled)


def flag(name: str, container=st) -> bool:
    default, label, help_ = FLAGS[name]
    return container.toggle(label, key=f"p_{name}", help=help_)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=210)
    st.selectbox("Start from a preset", list(PRESETS), key="preset", on_change=_on_preset,
                 help="Load a ready-made scenario. You can then fine-tune any parameter below.")

    with st.expander("① Source & timing", expanded=True):
        st.radio("Deposited energy", E_MODES, key="e_mode", horizontal=True)
        mode = st.session_state["e_mode"]
        if mode == "Fixed value(s)":
            st.text_input("Energies (keV)", key="e_list",
                          help="One or several values separated by commas, e.g. “10, 25, 100”. "
                               "With fixed arrival times they are used in order; otherwise they are resampled.")
        elif mode == "Gaussian":
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            c1.number_input("Mean (keV)", key="e_mu", min_value=0.0, step=1.0)
            c2.number_input("Std. dev. (keV)", key="e_sigma", min_value=0.0, step=1.0)
            st.number_input("Samples drawn", key="e_n", min_value=1, max_value=1_000_000, step=100,
                            help="Size of the energy pool; it is resampled if more events occur.")
        elif mode == "Uniform":
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            c1.number_input("From (keV)", key="e_lo", min_value=0.0, step=1.0)
            c2.number_input("To (keV)", key="e_hi", min_value=0.0, step=1.0)
            st.number_input("Samples drawn", key="e_n", min_value=1, max_value=1_000_000, step=100,
                            help="Size of the energy pool; it is resampled if more events occur.")
        else:
            st.file_uploader("Spectrum file (.txt / .csv)", type=["txt", "csv", "dat", "tsv"],
                             key="e_file", on_change=_on_spectrum_upload,
                             help="First column = deposited energies in keV (e.g. a Geant4 / MCNP output). "
                                  "Header lines are ignored. Events draw energies from this list.")
            spec = st.session_state.get("spectrum")
            if st.session_state.get("spectrum_error"):
                st.error(st.session_state["spectrum_error"])
            elif spec:
                v = spec["values"]
                st.caption(f"**{spec['name']}** — {v.size:,} energies, "
                           f"{v.min():.4g} – {v.max():.4g} keV (mean {v.mean():.4g} keV)")

        st.radio("Arrival times", T_MODES, key="t_mode", horizontal=True)
        if st.session_state["t_mode"] == "Fixed times":
            st.text_input("Times (ns)", key="t_list",
                          help="Comma-separated arrival times within the frame, e.g. “1, 250, 600”.")
        else:
            number("lambda_")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("tN", container=c1)
        number("fS", container=c2)

    with st.expander("② Scintillator"):
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("L", container=c1)
        number("F", container=c2)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("tau1", container=c1)
        number("tau2", container=c2)
        number("nChannel")
        st.markdown("**Prompt light** · ionisation quenching")
        q = flag("quenching")
        number("kB", disabled=not q)
        st.markdown("**Delayed light** · yield model")
        tta = flag("TTA_yield")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("eta", disabled=not tta, container=c1)
        number("Sa", disabled=not tta, container=c2)
        number("p2", disabled=tta)
        st.markdown("**Delayed light** · time shape")
        flag("TTA_kinetics")
        number("nE", disabled=not (q or tta))

    with st.expander("③ Photodetector"):
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("rendQ", container=c1)
        number("C", container=c2)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("G0", container=c1)
        number("sigma_G", container=c2)
        number("tauS")
        st.radio("Output polarity", [-1, 1], key="p_I", horizontal=True,
                 format_func=lambda v: "Positive pulses (I = −1)" if v == -1 else "Negative pulses (I = +1)")
        ap = flag("afterPulses")
        number("pA", disabled=not ap)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("tauA", disabled=not ap, container=c1)
        number("sigmaA", disabled=not ap, container=c2)
        dn = flag("darkNoise")
        number("fD", disabled=not dn)

    with st.expander("④ Analog electronics"):
        en = flag("electronicNoise")
        number("sigmaRMS", disabled=not en)
        pr = flag("pream")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("G1", disabled=not pr, container=c1)
        number("tauRC", disabled=not pr, container=c2)
        am = flag("ampli")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("G2", disabled=not am, container=c1)
        number("tauCR", disabled=not am, container=c2)
        number("nCR", disabled=not am)

    with st.expander("⑤ Digitizer"):
        dg = flag("digitization")
        number("fc", disabled=not dg)
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        number("R", disabled=not dg, container=c1)
        number("Vs", disabled=not dg, container=c2)

    with st.expander("⚙ Run options & configuration"):
        st.radio("Random seed", ["Fixed", "New each run"], key="seed_mode", horizontal=True,
                             help="A fixed seed makes every run reproducible.")
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        c1.number_input("Seed", key="seed", min_value=0, max_value=2**31 - 1, step=1,
                        disabled=st.session_state["seed_mode"] != "Fixed")
        c2.button("🎲", on_click=_on_new_seed, help="Draw a new random seed")
        st.toggle("Live update", key="live",
                  help=f"Re-run automatically when a parameter changes, if the run is expected to take "
                       f"less than {LIVE_LIMIT_S:g} s.")
        st.divider()
        st.file_uploader("Load a configuration (.json)", type=["json"], key="cfg_file",
                         on_change=_on_config_upload)
        msg = st.session_state.pop("cfg_msg", None)
        if msg:
            getattr(st, msg[0])(msg[1])
        _stretch(st.button, "↺ Reset to preset", on_click=_on_reset,
                 help="Restore all parameters of the selected preset.")

    st.caption(f"scintiPulses {_version()} · BIPM · [Paper]({DOI_URL}) · [GitHub]({REPO_URL})")


# ----------------------------------------------------------------------------- state of the run
errors: list = []
notes: list = []
kw = current_kwargs()
espec = energy_spec(errors)
tspec = timing_spec(kw, errors, notes)
validate(kw, errors, notes)
cost = estimate_cost(kw, espec, tspec)
if tspec["mode"] == "Poisson process" and cost["events"] < 1:
    notes.append(f"Only ≈ {cost['events']:.2g} event expected in the frame (λ × duration). "
                 "Increase the count rate or the frame duration to see pulses.")
seed_fixed = st.session_state["seed_mode"] == "Fixed"
signature = run_signature(kw, espec, tspec, seed_fixed, st.session_state["seed"])
res = st.session_state.get("result")
stale = res is None or res["sig"] != signature

# ----------------------------------------------------------------------------- header
h1, h2 = st.columns([5, 1.3], vertical_alignment="center")
with h1:
    st.markdown('<div class="sp-title"><span>scintiPulses</span> simulator</div>'
                '<div class="sp-sub">From energy deposition to digitized waveform: '
                'simulate realistic scintillation-detector signals.</div>', unsafe_allow_html=True)
long_run = cost["seconds"] > LONG_RUN_S
with h2:
    run_clicked = _stretch(
        st.button, "Run simulation", type="primary", icon=":material/play_arrow:",
        disabled=bool(errors) or (long_run and not st.session_state.get("allow_long")),
        help="Run the simulation with the current parameters.")

active = set(enabled_stages(kw))
chips = []
for key, short, *_ in STAGES:
    cls = "on" if key in active else "off"
    chips.append(f'<span class="sp-chip {cls}" title="{STAGE_INFO[key][2]} ({key})">{short}</span>')
st.markdown('<div class="sp-chain">' + '<span class="sp-arrow">➜</span>'.join(chips) + "</div>",
            unsafe_allow_html=True)

st.caption(
    f"{cost['samples']:,} samples · Δt = {fmt_si(1 / kw['fS'], 's')} · "
    f"{'≈ ' if tspec['mode'] == 'Poisson process' else ''}{cost['events']:.3g} event(s) expected · "
    f"estimated run time ≈ {fmt_duration(cost['seconds'])}")

for e in errors:
    st.error(e, icon=":material/error:")
for nt in notes:
    st.warning(nt, icon=":material/warning:")
if long_run and not errors:
    st.checkbox(f"I understand this run may take about {fmt_duration(cost['seconds'])}.",
                key="allow_long")

auto = st.session_state["live"] and stale and cost["seconds"] < LIVE_LIMIT_S
if not errors and (run_clicked or auto):
    seed = st.session_state["seed"] if seed_fixed else secrets.randbelow(2**31 - 1)
    try:
        with st.spinner("Simulating the detector signal…"):
            res = run_simulation(kw, espec, tspec, seed)
        res["sig"] = signature
        st.session_state["result"] = res
        st.session_state.pop("csv_cache", None)
        stale = False
    except Exception as exc:  # noqa: BLE001
        st.error(f"The simulation failed: {exc}", icon=":material/error:")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())

if res is not None and stale:
    st.info("Parameters changed since the last run — press **Run simulation** to update the results.",
            icon=":material/sync:")

# ----------------------------------------------------------------------------- results
tab_wave, tab_chain, tab_events, tab_light, tab_export, tab_help = st.tabs([
    ":material/show_chart: Waveforms", ":material/account_tree: Signal chain",
    ":material/scatter_plot: Events", ":material/flare: Light model",
    ":material/download: Export", ":material/help: Guide"])


def _no_result(container) -> None:
    container.info("No results yet. Set up the detector in the sidebar, then press **Run simulation**.",
                   icon=":material/play_circle:")


def _channel_picker(res: dict, key: str) -> int:
    n_ch = res["kw"]["nChannel"]
    if n_ch == 1:
        return 0
    choice = st.radio("Channel", list(range(1, n_ch + 1)), key=key, horizontal=True,
                      format_func=lambda c: f"PMT {c}")
    return int(choice) - 1


def _trace(key: str, arr: np.ndarray, x: np.ndarray, t_scale: float, t_unit: str) -> go.Scatter:
    xs, ys = decimate(x, arr)
    unit = "V" if STAGE_INFO[key][3] == "volt" else "count"
    return go.Scattergl(
        x=xs / t_scale, y=ys, mode="lines", name=f"{STAGE_INFO[key][2]} ({key})",
        line=dict(color=stage_color(key), width=2 if key == "v0" else 1.5,
                  dash="dash" if key == "v0" else "solid",
                  shape="hv" if unit == "count" or key == "v8" else "linear"),
        hovertemplate=f"%{{y:.4g}} {'' if unit == 'count' else 'V'}<extra>{key}</extra>",
    )


if res is not None:
    rkw = res["kw"]
    t = res["t"]
    t_scale, t_unit = time_unit(t[-1] if len(t) else 1e-6)
    r_active = enabled_stages(rkw)
    ev_idx = np.flatnonzero(res["y0"] > 0)
    last_v = final_stage(rkw)

    with tab_wave:
        ch = _channel_picker(res, "ch_wave")
        last = res["stages"][last_v][ch]
        pe = res["stages"]["v1"].sum()
        m = st.columns(5)
        m[0].metric("Events in frame", f"{ev_idx.size:,}", border=True,
                    help="Number of energy depositions inside the simulated frame.")
        m[1].metric("Photoelectrons", f"{pe:,.0f}", border=True,
                    help="Total photoelectrons over all channels (shot-noise stage v1).")
        m[2].metric("Peak amplitude", fmt_si(float(last[np.argmax(np.abs(last))]) if last.size else 0.0, "V"),
                    border=True, help=f"Largest excursion of the final stage ({last_v}).")
        m[3].metric("Samples", f"{t.size:,}", border=True, help=f"Δt = {fmt_si(1 / rkw['fS'], 's')}")
        m[4].metric("Run time", fmt_duration(res["runtime"]), border=True,
                    help=f"Seed {res['seed']} · run at {res['when']}")

        count_opts = [k for k in r_active if STAGE_INFO[k][3] == "count"]
        volt_opts = [k for k in r_active if STAGE_INFO[k][3] == "volt"]
        for skey, opts, default in (("sel_count", count_opts, ["v0", "v1"]),
                                    ("sel_volt", volt_opts, sorted({"v4", last_v}))):
            cur = st.session_state.get(skey)
            st.session_state[skey] = [k for k in (cur if cur is not None else default) if k in opts]
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        c1.pills("Charge domain", count_opts, selection_mode="multi", key="sel_count",
                 format_func=lambda k: STAGE_INFO[k][1])
        c2.pills("Voltage domain", volt_opts, selection_mode="multi", key="sel_volt",
                 format_func=lambda k: STAGE_INFO[k][1])
        sel_c, sel_v = st.session_state["sel_count"], st.session_state["sel_volt"]
        panels = [p for p in (("count", sel_c), ("volt", sel_v)) if p[1]]
        if not panels:
            st.info("Select at least one stage above to plot it.")
        else:
            fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.07)
            for row, (domain, keys) in enumerate(panels, start=1):
                for k in keys:
                    arr = res["stages"][k] if k == "v0" else res["stages"][k][ch]
                    fig.add_trace(_trace(k, arr, t, t_scale, t_unit), row=row, col=1)
                fig.update_yaxes(title_text="Count per sample" if domain == "count" else "Voltage (V)",
                                 exponentformat="SI" if domain == "volt" else "none", row=row, col=1)
            if 0 < ev_idx.size <= 500:
                fig.add_trace(go.Scatter(
                    x=t[ev_idx] / t_scale, y=np.zeros(ev_idx.size), mode="markers", name="Energy deposits",
                    marker=dict(symbol="triangle-up", size=10, color="#666666" if not is_dark() else "#9c9c9c",
                                line=dict(width=1, color="rgba(255,255,255,.8)")),
                    customdata=res["y0"][ev_idx],
                    hovertemplate="E = %{customdata:.4g} keV<extra>event</extra>"), row=1, col=1)
            fig.update_xaxes(title_text=f"Time ({t_unit})", row=len(panels), col=1)
            show_fig(style_fig(fig, 300 + 230 * len(panels)))
            if t.size > MAX_PLOT_POINTS:
                st.caption("Long traces are drawn as a min/max envelope for speed; zoom in for detail. "
                           "Exports always contain every sample.")
            else:
                st.caption("Drag to zoom · double-click to reset · camera icon saves an SVG.")

    with tab_chain:
        st.markdown("Each panel shows the signal **after** one stage of the detector chain. "
                    "Inactive stages are skipped (their output equals their input).")
        ch2 = _channel_picker(res, "ch_chain")
        fig = make_subplots(rows=len(r_active), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                            subplot_titles=[f"{STAGE_INFO[k][2]} ({k})" for k in r_active])
        for row, k in enumerate(r_active, start=1):
            arr = res["stages"][k] if k == "v0" else res["stages"][k][ch2]
            fig.add_trace(_trace(k, arr, t, t_scale, t_unit), row=row, col=1)
            fig.update_yaxes(exponentformat="SI" if STAGE_INFO[k][3] == "volt" else "none",
                             title_text="V" if STAGE_INFO[k][3] == "volt" else "count", row=row, col=1)
        fig.update_xaxes(title_text=f"Time ({t_unit})", row=len(r_active), col=1)
        fig.update_annotations(font_size=13, x=0, xanchor="left")
        show_fig(style_fig(fig, 175 * len(r_active) + 60, legend=False))

    with tab_events:
        if ev_idx.size == 0:
            st.info("No energy deposition fell inside the frame. Increase the count rate or the frame duration.")
        else:
            st.markdown(f"**{ev_idx.size:,} event(s)** in the frame.")
            table = {
                f"Arrival time ({t_unit})": np.round(t[ev_idx] / t_scale, 6),
                "Deposited energy (keV)": np.round(res["y0"][ev_idx], 6),
                "Mean prompt photons": np.round(res["y1"][ev_idx], 3),
            }
            c1, c2 = st.columns([1, 1])
            with c1:
                _stretch(st.dataframe, table, hide_index=True, height=min(420, 38 + 35 * ev_idx.size))
            if ev_idx.size > 1:
                with c2:
                    hfig = go.Figure(go.Histogram(
                        x=res["y0"][ev_idx], marker=dict(color=palette()[0]),
                        hovertemplate="%{x} keV<br>%{y} event(s)<extra></extra>"))
                    st.markdown("**Deposited energy distribution**")
                    hfig.update_layout(bargap=0.05)
                    hfig.update_xaxes(title_text="Energy (keV)")
                    hfig.update_yaxes(title_text="Events")
                    show_fig(style_fig(hfig, 360, legend=False))
else:
    for tb in (tab_wave, tab_chain, tab_events):
        with tb:
            _no_result(st)

def _light_model() -> None:
    st.markdown("Analytic view of the photophysics model for the **current settings** "
                "(no stochastic simulation needed — updates instantly).")
    first_E = 10.0
    if espec["mode"] == "Fixed value(s)" and espec.get("values_keV"):
        first_E = float(espec["values_keV"][0])
    elif espec["mode"] == "Gaussian":
        first_E = float(espec["mean_keV"])
    elif espec["mode"] == "Uniform":
        first_E = float((espec["low_keV"] + espec["high_keV"]) / 2)
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    E_prev = c1.number_input("Electron energy (keV)", min_value=0.01, value=max(first_E, 0.01), step=1.0,
                             key=f"lm_E_{first_E}")
    log_y = c2.toggle("Logarithmic intensity axis", value=True, key="lm_log")
    model_keys = ("kB", "eta", "Sa", "nE", "L", "p2", "quenching", "TTA_yield")
    Eq, n_p, n_d = mean_yields(E_prev, tuple((k, kw[k]) for k in model_keys))
    m = st.columns(4)
    m[0].metric("Quenched energy", f"{Eq:.4g} keV", border=True,
                help="Birks-quenched energy driving the prompt yield (equals E without quenching).")
    m[1].metric("Mean prompt photons", f"{n_p:.4g}", border=True)
    m[2].metric("Mean delayed photons", f"{n_d:.4g}", border=True,
                help=f"Delayed fraction {n_d / (n_p + n_d):.1%}" if n_p + n_d > 0 else None)
    m[3].metric("Mean photoelectrons", f"{(n_p + n_d) * kw['rendQ']:.4g}", border=True,
                help="(prompt + delayed) × quantum efficiency, summed over all channels.")

    tau1, tau2 = kw["tau1"], kw["tau2"]
    tt = np.linspace(0, max(10 * tau1, 8 * tau2), 2000)
    prompt = n_p / tau1 * np.exp(-tt / tau1)
    if kw["TTA_kinetics"]:  # King–Voltz arrival law, survival (1+t/τ₂)^(−1/2)
        delayed = n_d / (2 * tau2) * (1 + tt / tau2) ** -1.5
    else:
        delayed = n_d / tau2 * np.exp(-tt / tau2)
    ts, tu = time_unit(tt[-1])
    pfig = go.Figure()
    for name, y, col, dash in (("Total", prompt + delayed, palette()[0], "solid"),
                               ("Prompt", prompt, palette()[1], "dash"),
                               ("Delayed", delayed, palette()[2], "dot")):
        pfig.add_trace(go.Scatter(x=tt / ts, y=y * 1e-9, name=name, mode="lines",
                                  line=dict(color=col, width=2, dash=dash),
                                  hovertemplate="%{y:.4g} photons/ns<extra>" + name + "</extra>"))
    st.markdown(f"**Light emission for one {E_prev:g} keV electron** — "
                f"{'King–Voltz' if kw['TTA_kinetics'] else 'exponential'} delayed kinetics")
    pfig.update_xaxes(title_text=f"Time after interaction ({tu})")
    pfig.update_yaxes(title_text="Photon emission rate (photons/ns)", type="log" if log_y else "linear")
    if log_y:
        peak = float((prompt + delayed).max() * 1e-9)
        if peak > 0:
            pfig.update_yaxes(range=[np.log10(peak) - 5, np.log10(peak) + 0.3], dtick=1,
                              exponentformat="power")
    show_fig(style_fig(pfig, 380))

    E_grid, dedx, qf, dly = yield_curves(kw["kB"], kw["eta"], kw["Sa"], kw["nE"], kw["L"], kw["p2"],
                                         kw["quenching"], kw["TTA_yield"])
    cols = st.columns(3)
    for col, (title, y, ytitle, ci) in zip(cols, (
            ("Electron stopping power", dedx, "dE/dx (MeV/cm)", 0),
            ("Prompt quenching factor Q(E)/E" + ("" if kw["quenching"] else " — quenching off"), qf, "Q(E)/E", 1),
            ("Delayed photons per keV", dly, "photons/keV", 2))):
        f = go.Figure(go.Scatter(x=E_grid, y=y, mode="lines+markers",
                                 line=dict(color=palette()[0], width=2), marker=dict(size=6),
                                 hovertemplate="E = %{x:.3g} keV<br>%{y:.4g}<extra></extra>"))
        f.update_xaxes(type="log", title_text="Electron energy (keV)")
        f.update_yaxes(title_text=ytitle)
        with col:
            st.markdown(f"**{title}**")
            show_fig(style_fig(f, 300, legend=False))
    st.caption("Stopping power: Bethe (≥ 20 keV) + Joy–Luo (< 20 keV) in an organic liquid scintillator. "
               "See docs/photophysics_model.md for the full derivation.")

with tab_light:
    try:
        _light_model()
    except Exception as exc:  # noqa: BLE001 - keep the rest of the page usable
        st.error(f"The light-model preview failed: {exc}", icon=":material/error:")


with tab_export:
    if res is None:
        _no_result(st)
    else:
        st.markdown("Everything needed to **reproduce, share or post-process** the last run "
                    f"(seed **{res['seed']}**, {res['when']}).")
        script = python_script(res["kw"], res["espec"], res["tspec"], res["seed"])
        cfg = json.dumps(config_dict(res["kw"], res["espec"], res["tspec"], res["seed"]), indent=2)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _stretch(st.download_button, "Python script", script, file_name="scintipulses_run.py",
                     mime="text/x-python", icon=":material/code:")
        with c2:
            _stretch(st.download_button, "Configuration (JSON)", cfg, file_name="scintipulses_config.json",
                     mime="application/json", icon=":material/settings:",
                     help="Reload it later from ⚙ Run options & configuration in the sidebar.")
        with c3:
            _stretch(st.download_button, "Waveforms (NPZ)", waveforms_npz(res), file_name="scintipulses_waveforms.npz",
                     mime="application/octet-stream", icon=":material/database:",
                     help="Compressed NumPy archive: t, v0 … v8, y0, y1 (numpy.load).")
        with c4:
            cache = st.session_state.get("csv_cache")
            if cache and cache[0] == res["id"]:
                _stretch(st.download_button, "Waveforms (CSV)", cache[1], file_name="scintipulses_waveforms.csv",
                         mime="text/csv", icon=":material/table:")
            else:
                n_cols = 1 + sum(a.shape[0] if a.ndim > 1 else 1 for a in res["stages"].values())
                if _stretch(st.button, "Prepare CSV", icon=":material/table:",
                            help=f"{t.size:,} rows × {n_cols} columns"):
                    with st.spinner("Writing CSV…"):
                        st.session_state["csv_cache"] = (res["id"], waveforms_csv(res))
                    st.rerun()
        if res["espec"]["mode"] == "Spectrum file":
            st.caption(f"The script reads the spectrum from **{res['espec']['file']}** — "
                       "keep that file next to the script.")
        st.markdown("##### Reproduce this run in Python")
        st.code(script, language="python")

with tab_help:
    st.markdown(f"""
#### Getting started
1. **Pick a preset** at the top of the sidebar, or keep the quick-start single pulse.
2. **Describe the source** in *① Source & timing*: deposited energies (fixed, Gaussian, uniform,
   or a spectrum file from Geant4 / MCNP / FLUKA) and arrival times (fixed or Poisson).
3. **Configure the detector**, stage by stage (②–⑤). Switches turn each physical effect on or off;
   parameters of inactive effects are greyed out.
4. **Run** — with *Live update* on, short simulations re-run by themselves as you edit.
5. **Explore and export**: zoom on waveforms, compare stages, inspect the light model, and download
   a Python script that reproduces the run exactly.

#### The signal chain
| Output | Stage | Unit |
|:--|:--|:--|
| `v0` | Ideal (deterministic) illumination function — prompt + delayed emission | photons / sample |
| `v1` | Quantum illumination: photon statistics, quantum efficiency, channel sharing | e⁻ / sample |
| `v2` | + PMT after-pulses | e⁻ / sample |
| `v3` | + thermionic dark counts | e⁻ / sample |
| `v4` | PMT anode voltage: Gaussian pulse of width τ_S and peak G₀e/C per photoelectron | V |
| `v5` | + Johnson–Nyquist thermal noise | V |
| `v6` | Charge-sensitive preamplifier (integrates the anode charge, decay τ_RC) | V |
| `v7` | CRⁿ fast shaper | V |
| `v8` | Digitizer: anti-aliasing filter, quantisation, saturation | V |

#### Tips
- The estimated run time is shown under the stage bar. The cost grows with
  *(number of events) × (number of samples)*: for long frames, lower the sampling rate.
- Use a **fixed seed** to compare parameter changes on identical random draws.
- The *Light model* tab is instant: use it to tune τ₁, τ₂, kB, η, Sₐ before running.

#### Citation
If you use scintiPulses in your research, please cite: *Simulation of scintillation detector signals*,
EPJ Web of Conferences (2025), [doi:10.1051/epjconf/202533810001]({DOI_URL}).

<span class="sp-muted">scintiPulses {_version()} · MIT licence · maintained at BIPM · [{REPO_URL}]({REPO_URL})</span>
""", unsafe_allow_html=True)
