#!/usr/bin/env python
"""
Interactive Streamlit dashboard for the Balikpapan-like 1D shallow-water
tidal solver in `regime_diagram.py`.

Inputs (sidebar)
----------------
- Tidal forcing at the mouth (M2, S2, K1, O1) amplitude and phase lag
- Estuary geometry (length, mouth width, convergence length, depths)
- Physical settings (drag, wet/dry floor)
- Numerics (grid cells, spinup/analysis windows, save interval)
- Interest points along the estuary

Outputs (tabs)
--------------
- Estuary geometry (planform width + bathymetry)
- Water level time series at each interest point
- Harmonic analysis: amplitude and phase change of every constituent
- Asymmetry change (statistical TDA skewness + harmonic decomposition)
- Tidal range and percentage of mouth tidal range along the estuary

Run with:
    conda activate estuary-dashboard
    export MPLCONFIGDIR=/Users/fkhadami/Documents/piton_pasut_estuari_claude/.mplconfig
    streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
"""

from __future__ import annotations

import io
import os
import time
from datetime import date, datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Reuse the JIT-compiled kernel from the original script so the physics here
# is *exactly* the physics in regime_diagram.py.
from regime_diagram import _run_kernel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

G = 9.81

OMEGA = {
    "M2": 2.0 * np.pi / (12.4206 * 3600.0),
    "S2": 2.0 * np.pi / (12.0000 * 3600.0),
    "K1": 2.0 * np.pi / (23.9345 * 3600.0),
    "O1": 2.0 * np.pi / (25.8193 * 3600.0),
}
OMEGA_OT = {
    "M4":   2.0 * OMEGA["M2"],
    "MS4":  OMEGA["M2"] + OMEGA["S2"],
    "M6":   3.0 * OMEGA["M2"],
    "MO3":  OMEGA["M2"] + OMEGA["O1"],
    "2MK5": 2.0 * OMEGA["M2"] + OMEGA["K1"],
    "S4":   2.0 * OMEGA["S2"],
}

# Defaults: amplitudes / phase lags from observed Balikpapan harmonic
# constants; geometry / physics from regime_diagram.py. Phase lag values
# are local phase lags (degrees) referenced to the simulation start (t = 0).
DEFAULTS = {
    # Tidal constituents at the mouth (local phase lag in degrees)
    "A_M2": 0.533,  "PHI_M2": 285.231,
    "A_S2": 0.469,  "PHI_S2": 327.873,
    "A_K1": 0.253,  "PHI_K1": 152.790,
    "A_O1": 0.146,  "PHI_O1": 144.484,
    # Geometry (Balikpapan-like)
    "L_EST": 36_000.0,
    "B0": 14_500.0,
    "B_CONV": 17_740.0,
    "H_MOUTH": 10.0,
    "H_HEAD": 2.5,
    # Physical
    "CD": 0.004,
    "H_MIN": 0.15,
    # Numerics
    "N_CELLS": 360,
    "T_SPINUP_DAYS": 3,
    "T_ANALYSIS_DAYS": 15,
    "DT_SAVE": 600.0,
    "CFL_SAFETY": 0.45,
    # Simulation window mode
    "SIM_MODE": "Duration (days)",   # or "Date range"
    "START_DATE": date(2024, 1, 1),
    "END_DATE": date(2024, 1, 16),
    # Interest points (km)
    "INTEREST_KM": "0, 5, 10, 15, 20, 25, 30, 35",
    # Profile sampling for along-estuary plots
    "N_PROFILE": 19,
}

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ---------------------------------------------------------------------------
# Diagnostics that depend on harmonic analysis
# ---------------------------------------------------------------------------

def harmonic_analysis(t: np.ndarray, eta: np.ndarray) -> dict:
    """Least-squares harmonic fit using OMEGA + OMEGA_OT.

    Returns a dict mapping name -> (amplitude_m, phase_lag_deg) using the
    convention y = a cos(omega t - phi).
    """
    constituents = {**OMEGA, **OMEGA_OT}
    names = list(constituents.keys())
    omegas = np.array([constituents[k] for k in names])
    nc = len(names)

    a = np.empty((t.size, 1 + 2 * nc))
    a[:, 0] = 1.0
    for i, w in enumerate(omegas):
        a[:, 1 + 2 * i] = np.cos(w * t)
        a[:, 2 + 2 * i] = np.sin(w * t)

    coeffs, *_ = np.linalg.lstsq(a, eta, rcond=None)

    out = {"Z0": (float(coeffs[0]), 0.0)}
    for i, name in enumerate(names):
        c = coeffs[1 + 2 * i]
        s = coeffs[2 + 2 * i]
        amp = float(np.hypot(c, s))
        phase = float(np.degrees(np.arctan2(s, c)) % 360.0)
        out[name] = (amp, phase)
    return out


def stat_skewness_tda(eta: np.ndarray, dt_save: float) -> float:
    """Statistical skewness of d(eta)/dt -- tidal-duration asymmetry."""
    deta = np.gradient(eta, dt_save)
    sigma = np.std(deta, ddof=1)
    if sigma < 1e-15:
        return 0.0
    return float(np.mean(((deta - deta.mean()) / sigma) ** 3))


def gamma2(a1, w1, p1, a2, w2, p2):
    num = 0.75 * a1 ** 2 * w1 ** 2 * a2 * w2 \
        * np.sin(2.0 * np.radians(p1) - np.radians(p2))
    den = (0.5 * (a1 ** 2 * w1 ** 2 + a2 ** 2 * w2 ** 2)) ** 1.5
    return num / den if abs(den) > 1e-30 else 0.0


def gamma3(a1, w1, p1, a2, w2, p2, a3, w3, p3):
    num = 1.5 * a1 * w1 * a2 * w2 * a3 * w3 \
        * np.sin(np.radians(p1) + np.radians(p2) - np.radians(p3))
    den = (0.5 * (a1 ** 2 * w1 ** 2 + a2 ** 2 * w2 ** 2
                  + a3 ** 2 * w3 ** 2)) ** 1.5
    return num / den if abs(den) > 1e-30 else 0.0


def phi2(g2, a1, w1, a2, w2, energy_sum):
    return g2 * ((a1 ** 2 * w1 ** 2 + a2 ** 2 * w2 ** 2) / energy_sum) ** 1.5


def phi3(g3, a1, w1, a2, w2, a3, w3, energy_sum):
    return g3 * ((a1 ** 2 * w1 ** 2 + a2 ** 2 * w2 ** 2
                  + a3 ** 2 * w3 ** 2) / energy_sum) ** 1.5


def skewness_components(ha: dict) -> dict:
    constituents = {**OMEGA, **OMEGA_OT}
    energy = sum(ha[c][0] ** 2 * constituents[c] ** 2
                 for c in constituents if c in ha)
    if energy < 1e-30:
        return {"M2-M4": 0.0, "M2-K1-O1": 0.0,
                "M2-S2-MS4": 0.0, "total": 0.0}

    g_pair = gamma2(ha["M2"][0], OMEGA["M2"], ha["M2"][1],
                    ha["M4"][0], OMEGA_OT["M4"], ha["M4"][1])
    p_pair = phi2(g_pair, ha["M2"][0], OMEGA["M2"],
                  ha["M4"][0], OMEGA_OT["M4"], energy)

    g_mko = gamma3(ha["M2"][0], OMEGA["M2"], ha["M2"][1],
                   ha["K1"][0], OMEGA["K1"], ha["K1"][1],
                   ha["O1"][0], OMEGA["O1"], ha["O1"][1])
    p_mko = phi3(g_mko, ha["M2"][0], OMEGA["M2"],
                 ha["K1"][0], OMEGA["K1"],
                 ha["O1"][0], OMEGA["O1"], energy)

    g_ms4 = gamma3(ha["M2"][0], OMEGA["M2"], ha["M2"][1],
                   ha["S2"][0], OMEGA["S2"], ha["S2"][1],
                   ha["MS4"][0], OMEGA_OT["MS4"], ha["MS4"][1])
    p_ms4 = phi3(g_ms4, ha["M2"][0], OMEGA["M2"],
                 ha["S2"][0], OMEGA["S2"],
                 ha["MS4"][0], OMEGA_OT["MS4"], energy)

    return {
        "M2-M4": p_pair,
        "M2-K1-O1": p_mko,
        "M2-S2-MS4": p_ms4,
        "total": p_pair + p_mko + p_ms4,
    }


# ---------------------------------------------------------------------------
# Grid + simulation wrapper
# ---------------------------------------------------------------------------

def build_grid(p: dict):
    """Return (x_eta, x_u, b_eta, b_u, h0_eta, h0_u, dx) given parameters."""
    L = p["L_EST"]
    n = int(p["N_CELLS"])
    dx = L / n
    x_eta = np.linspace(0.0, L, n + 1)
    x_u = 0.5 * (x_eta[:-1] + x_eta[1:])
    b_eta = p["B0"] * np.exp(-x_eta / p["B_CONV"])
    b_u = p["B0"] * np.exp(-x_u / p["B_CONV"])
    h0_eta = p["H_MOUTH"] - (p["H_MOUTH"] - p["H_HEAD"]) * (x_eta / L) ** 0.65
    h0_u = p["H_MOUTH"] - (p["H_MOUTH"] - p["H_HEAD"]) * (x_u / L) ** 0.65
    return x_eta, x_u, b_eta, b_u, h0_eta, h0_u, dx


def run_simulation(p: dict, station_x: np.ndarray) -> dict:
    """Run one forward simulation at the requested station x-locations.

    Returns a dict with t, eta(t, station), grid arrays, and metadata.
    """
    x_eta, x_u, b_eta, b_u, h0_eta, h0_u, dx = build_grid(p)
    n = int(p["N_CELLS"])

    c_max = np.sqrt(G * p["H_MOUTH"]) + 1.5
    dt = p["CFL_SAFETY"] * dx / c_max
    t_spinup = p["T_SPINUP_DAYS"] * 86400.0
    t_analysis = p["T_ANALYSIS_DAYS"] * 86400.0
    t_total = t_spinup + t_analysis
    nt = int(t_total / dt)
    save_every = max(1, int(p["DT_SAVE"] / dt))

    station_idxs = np.array(
        [int(np.argmin(np.abs(x_eta - xp))) for xp in station_x],
        dtype=np.int64,
    )

    t0 = time.perf_counter()
    t, eta, max_u, ok = _run_kernel(
        p["A_S2"], h0_eta, h0_u, b_eta, b_u,
        station_idxs[0], station_idxs,
        dt, dx, n, nt, t_spinup, save_every,
        OMEGA["M2"], OMEGA["S2"], OMEGA["K1"], OMEGA["O1"],
        p["A_M2"], p["A_K1"], p["A_O1"],
        np.deg2rad(p["PHI_M2"]), np.deg2rad(p["PHI_S2"]),
        np.deg2rad(p["PHI_K1"]), np.deg2rad(p["PHI_O1"]),
        p["CD"], G, p["H_MIN"],
    )
    wall = time.perf_counter() - t0

    return {
        "t": t,
        "eta": eta,
        "stable": bool(ok and np.all(np.isfinite(eta))),
        "max_u": float(max_u),
        "wall": wall,
        "x_eta": x_eta,
        "b_eta": b_eta,
        "h0_eta": h0_eta,
        "station_x": np.asarray(station_x, dtype=float),
        "station_idxs": station_idxs,
        "dt": dt,
        "n_steps": nt,
    }


# ---------------------------------------------------------------------------
# Plot helpers (matplotlib -> Streamlit)
# ---------------------------------------------------------------------------

def fig_geometry(x_eta, b_eta, h0_eta, interest_x):
    """Two-row figure: true-scale planform on top, bathymetry below.

    The planform uses an equal aspect ratio so that 1 km along the channel
    looks the same as 1 km across — the estuary shape is drawn to scale.
    """
    x_km = x_eta / 1e3
    half_w_km = 0.5 * b_eta / 1e3

    # Pick a figure height that gives the planform its true aspect at the
    # widest point, with a fixed-height bathymetry panel below.
    L_km = float(x_km[-1] - x_km[0])
    W_max_km = float(2.0 * half_w_km.max())
    fig_w = 11.0
    plot_w_in = fig_w - 1.6                       # inches available for axes
    in_per_km = plot_w_in / L_km
    plan_h_in = max(1.4, W_max_km * in_per_km)    # true-scale planform height
    bathy_h_in = 3.6                              # fixed bathymetry height
    fig_h = plan_h_in + bathy_h_in + 1.6

    fig, axes = plt.subplots(
        2, 1, figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": [plan_h_in, bathy_h_in]},
    )

    ax = axes[0]
    ax.fill_between(x_km, -half_w_km, half_w_km, color="#aed6f1", alpha=0.9)
    ax.plot(x_km, half_w_km, color="#2471a3", lw=1.6)
    ax.plot(x_km, -half_w_km, color="#2471a3", lw=1.6)
    for xp in interest_x / 1e3:
        ax.axvline(xp, color="#7f8c8d", lw=0.7, ls=":", alpha=0.8)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("half-width (km)")
    ax.set_title("Planform shape (true scale, 1 km : 1 km)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.fill_between(x_km, -h0_eta, 0.0, color="#d2b48c", alpha=0.95)
    ax.plot(x_km, -h0_eta, color="#7d6608", lw=1.8)
    for xp in interest_x / 1e3:
        ax.axvline(xp, color="#7f8c8d", lw=0.7, ls=":", alpha=0.8)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("bed elevation rel. to mouth datum (m)")
    ax.set_title("Longitudinal bathymetry")
    ax.grid(alpha=0.25)

    fig.tight_layout(h_pad=1.2)
    return fig


def fig_water_level(t, eta, station_x, start_date=None):
    """Time series of η at each station.

    If `start_date` (datetime.date / datetime) is given, the x-axis shows
    real dates with t = 0 anchored to start_date. Otherwise the x-axis is
    days after spin-up.
    """
    n = eta.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(11.0, max(2.0, 1.6 * n)),
                             sharex=True)
    if n == 1:
        axes = [axes]

    if start_date is not None:
        if isinstance(start_date, datetime):
            t0 = start_date
        else:
            t0 = datetime.combine(start_date, datetime.min.time())
        x_axis = np.array([t0 + timedelta(seconds=float(s)) for s in t])
        x_label = "date"
    else:
        x_axis = t / 86400.0
        x_label = "time after spin-up (days)"

    for j, ax in enumerate(axes):
        ax.plot(x_axis, eta[:, j], color="#1f618d", lw=1.1)
        ax.axhline(0.0, color="#7f8c8d", lw=0.6)
        ax.set_ylabel("η (m)")
        ax.text(0.01, 0.88, f"x = {station_x[j] / 1e3:.1f} km",
                transform=ax.transAxes, ha="left", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="#95a5a6", lw=0.6))
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel(x_label)
    if start_date is not None:
        span_days = (x_axis[-1] - x_axis[0]).total_seconds() / 86400.0
        if span_days > 14:
            locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
            axes[-1].xaxis.set_major_locator(locator)
            axes[-1].xaxis.set_major_formatter(
                mdates.ConciseDateFormatter(locator))
        else:
            axes[-1].xaxis.set_major_formatter(
                mdates.DateFormatter("%Y-%m-%d"))
            fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout(h_pad=0.4)
    return fig


def fig_constituent_profile(profile_x_km, prof_amp, prof_phase, names):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    cmap = plt.cm.tab10
    for k, name in enumerate(names):
        axes[0].plot(profile_x_km, np.array(prof_amp[name]) * 100.0,
                     "o-", ms=4, lw=1.4, color=cmap(k % 10), label=name)
        axes[1].plot(profile_x_km, prof_phase[name],
                     "o-", ms=4, lw=1.4, color=cmap(k % 10), label=name)
    axes[0].set_xlabel("distance from mouth (km)")
    axes[0].set_ylabel("amplitude (cm)")
    axes[0].set_title("Constituent amplitude along estuary")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2, loc="best")

    axes[1].set_xlabel("distance from mouth (km)")
    axes[1].set_ylabel("phase lag (deg)")
    axes[1].set_title("Constituent phase along estuary")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    return fig


def fig_asymmetry(profile_x_km, sk_stat, sk_pair, sk_mko, sk_triad, sk_total):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax = axes[0]
    ax.axhline(0.0, color="#888888", lw=0.7)
    ax.plot(profile_x_km, sk_stat, "o-", color="#8e44ad", ms=5, lw=1.6)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel(r"Sk(d$\eta$/dt)")
    ax.set_title("Statistical TDA skewness")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(0.0, color="#888888", lw=0.7)
    ax.plot(profile_x_km, sk_pair, "o-", color="#2980b9", ms=5, lw=1.6,
            label=r"$\phi$(M2-M4)")
    ax.plot(profile_x_km, sk_triad, "s-", color="#c0392b", ms=5, lw=1.6,
            label=r"$\phi$(M2-S2-MS4)")
    ax.plot(profile_x_km, sk_mko, "^-", color="#27ae60", ms=5, lw=1.6,
            label=r"$\phi$(M2-K1-O1)")
    ax.plot(profile_x_km, sk_total, "-", color="#222222", lw=2.0,
            label="total")
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("harmonic skewness")
    ax.set_title("Harmonic asymmetry decomposition")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_tidal_range(profile_x_km, tr_abs, tr_h_h0):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax = axes[0]
    ax.plot(profile_x_km, tr_abs, "o-", color="#1f618d", ms=5, lw=1.6)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("tidal range (m)")
    ax.set_title("Tidal range along estuary")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(1.0, color="#888888", lw=0.7, ls="--",
               label=r"$H/H_0 = 1$ (no change)")
    ax.plot(profile_x_km, tr_h_h0, "o-", color="#c0392b", ms=5, lw=1.6)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel(r"$H\,/\,H_0$")
    ax.set_title(r"$H/H_0$ (observation / mouth)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------

def parse_interest_km(text: str) -> list[float]:
    out = []
    for tok in text.replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def collect_inputs() -> dict:
    """Render the sidebar and return the parameter dict."""
    st.sidebar.header("Inputs")

    with st.sidebar.expander("Tidal constituents at the mouth", expanded=True):
        c1, c2 = st.columns(2)
        a_m2 = c1.number_input("M2 amp (m)", 0.0, 5.0, DEFAULTS["A_M2"], 0.01,
                               format="%.4f", key="A_M2")
        phi_m2 = c2.number_input("M2 phase (°)", 0.0, 360.0,
                                 DEFAULTS["PHI_M2"], 1.0, key="PHI_M2")
        a_s2 = c1.number_input("S2 amp (m)", 0.0, 5.0, DEFAULTS["A_S2"], 0.01,
                               format="%.4f", key="A_S2")
        phi_s2 = c2.number_input("S2 phase (°)", 0.0, 360.0,
                                 DEFAULTS["PHI_S2"], 1.0, key="PHI_S2")
        a_k1 = c1.number_input("K1 amp (m)", 0.0, 5.0, DEFAULTS["A_K1"], 0.01,
                               format="%.4f", key="A_K1")
        phi_k1 = c2.number_input("K1 phase (°)", 0.0, 360.0,
                                 DEFAULTS["PHI_K1"], 1.0, key="PHI_K1")
        a_o1 = c1.number_input("O1 amp (m)", 0.0, 5.0, DEFAULTS["A_O1"], 0.01,
                               format="%.4f", key="A_O1")
        phi_o1 = c2.number_input("O1 phase (°)", 0.0, 360.0,
                                 DEFAULTS["PHI_O1"], 1.0, key="PHI_O1")
        st.caption(
            f"S2/M2 = **{(a_s2 / a_m2 if a_m2 > 0 else 0):.3f}** "
            f"(Balikpapan ≈ 0.89)"
        )

    with st.sidebar.expander("Estuary geometry", expanded=True):
        l_est = st.number_input("Length L (m)", 1_000.0, 200_000.0,
                                DEFAULTS["L_EST"], 1_000.0, key="L_EST")
        b0 = st.number_input("Mouth width B0 (m)", 100.0, 100_000.0,
                             DEFAULTS["B0"], 100.0, key="B0")
        b_conv = st.number_input("Convergence length b (m)", 1_000.0,
                                 1_000_000.0, DEFAULTS["B_CONV"], 100.0,
                                 key="B_CONV")
        h_mouth = st.number_input("Depth at mouth (m)", 0.5, 200.0,
                                  DEFAULTS["H_MOUTH"], 0.5, key="H_MOUTH")
        h_head = st.number_input("Depth at head (m)", 0.1, 200.0,
                                 DEFAULTS["H_HEAD"], 0.1, key="H_HEAD")

    with st.sidebar.expander("Physical settings", expanded=False):
        cd = st.number_input("Bottom drag Cd", 0.0001, 0.1, DEFAULTS["CD"],
                             0.0001, format="%.4f", key="CD")
        h_min = st.number_input("Wet/dry floor (m)", 0.01, 5.0,
                                DEFAULTS["H_MIN"], 0.01, key="H_MIN")

    with st.sidebar.expander("Simulation window", expanded=True):
        sim_mode = st.radio(
            "Specify simulation as",
            ["Duration (days)", "Date range"],
            index=0 if DEFAULTS["SIM_MODE"] == "Duration (days)" else 1,
            key="SIM_MODE",
            horizontal=True,
        )
        t_spinup_days = st.number_input(
            "Spin-up (days)", 1, 30, DEFAULTS["T_SPINUP_DAYS"], 1,
            key="T_SPINUP_DAYS",
            help="Discarded before analysis; kept identical in both modes.",
        )
        if sim_mode == "Duration (days)":
            t_analysis_days = st.number_input(
                "Analysis (days)", 5, 60, DEFAULTS["T_ANALYSIS_DAYS"], 1,
                key="T_ANALYSIS_DAYS",
            )
            start_date = None
            end_date = None
        else:
            c1, c2 = st.columns(2)
            start_date = c1.date_input(
                "Start date", DEFAULTS["START_DATE"], key="START_DATE",
                help="t = 0 of the analysis window.",
            )
            end_date = c2.date_input(
                "End date", DEFAULTS["END_DATE"], key="END_DATE",
            )
            delta_days = (end_date - start_date).days
            if delta_days < 5:
                st.warning(
                    f"End date must be at least 5 days after start "
                    f"(currently {delta_days} d). Clamping to 5 days."
                )
                delta_days = 5
            t_analysis_days = int(delta_days)
            st.caption(
                f"Analysis window = **{t_analysis_days} d**, "
                f"plotted on real-date axis."
            )

    with st.sidebar.expander("Numerics", expanded=False):
        n_cells = st.number_input("Grid cells", 60, 2000,
                                  DEFAULTS["N_CELLS"], 10, key="N_CELLS")
        dt_save = st.number_input("Save interval (s)", 60.0, 3600.0,
                                  DEFAULTS["DT_SAVE"], 60.0, key="DT_SAVE")
        cfl = st.number_input("CFL safety", 0.1, 0.9,
                              DEFAULTS["CFL_SAFETY"], 0.05, key="CFL_SAFETY")

    with st.sidebar.expander("Interest points", expanded=True):
        interest_str = st.text_input(
            "Interest points (km, comma-separated)",
            DEFAULTS["INTEREST_KM"],
            key="INTEREST_KM",
            help="Used for water-level time series + per-point harmonic table.",
        )
        n_profile = st.number_input("Along-estuary samples", 5, 73,
                                    DEFAULTS["N_PROFILE"], 2,
                                    key="N_PROFILE",
                                    help="Used for amplitude/phase/range "
                                         "vs distance plots.")

    p = {
        "A_M2": a_m2, "PHI_M2": phi_m2,
        "A_S2": a_s2, "PHI_S2": phi_s2,
        "A_K1": a_k1, "PHI_K1": phi_k1,
        "A_O1": a_o1, "PHI_O1": phi_o1,
        "L_EST": l_est, "B0": b0, "B_CONV": b_conv,
        "H_MOUTH": h_mouth, "H_HEAD": h_head,
        "CD": cd, "H_MIN": h_min,
        "N_CELLS": int(n_cells),
        "T_SPINUP_DAYS": int(t_spinup_days),
        "T_ANALYSIS_DAYS": int(t_analysis_days),
        "DT_SAVE": dt_save,
        "CFL_SAFETY": cfl,
        "SIM_MODE": sim_mode,
        "START_DATE": start_date,
        "END_DATE": end_date,
        "INTEREST_STR": interest_str,
        "N_PROFILE": int(n_profile),
    }
    return p


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def render_outputs(p: dict, diag: dict, profile: dict) -> None:
    """All five output tabs."""
    interest_x = diag["station_x"]
    interest_km = interest_x / 1e3
    profile_x = profile["station_x"]
    profile_x_km = profile_x / 1e3
    profile_eta = profile["eta"]
    t = profile["t"]
    dt_save = p["DT_SAVE"]

    constituent_names = ["M2", "S2", "K1", "O1", "M4", "MS4", "M6"]

    # ----- per-profile-point harmonic + skewness diagnostics -----
    n_prof = profile_eta.shape[1]
    prof_amp = {n: [] for n in constituent_names}
    prof_phase = {n: [] for n in constituent_names}
    sk_stat = np.zeros(n_prof)
    sk_pair = np.zeros(n_prof)
    sk_mko = np.zeros(n_prof)
    sk_triad = np.zeros(n_prof)
    sk_total = np.zeros(n_prof)
    tr_abs = np.zeros(n_prof)

    for j in range(n_prof):
        eta_j = profile_eta[:, j]
        ha = harmonic_analysis(t, eta_j)
        for name in constituent_names:
            prof_amp[name].append(ha[name][0])
            prof_phase[name].append(ha[name][1])
        sc = skewness_components(ha)
        sk_pair[j] = sc["M2-M4"]
        sk_mko[j] = sc["M2-K1-O1"]
        sk_triad[j] = sc["M2-S2-MS4"]
        sk_total[j] = sc["total"]
        sk_stat[j] = stat_skewness_tda(eta_j, dt_save)
        tr_abs[j] = float(eta_j.max() - eta_j.min())

    tr_mouth = tr_abs[0] if tr_abs[0] > 1e-9 else 1.0  # H0
    # H/H0 = observation tidal range divided by mouth tidal range.
    # > 1 ⇒ amplification (H > H0); < 1 ⇒ damping (H < H0).
    tr_h_h0 = tr_abs / tr_mouth

    # ----- per-interest-point harmonic + range -----
    interest_eta = diag["eta"]
    n_int = interest_eta.shape[1]
    rows = []
    int_tr = np.zeros(n_int)
    for j in range(n_int):
        eta_j = interest_eta[:, j]
        ha = harmonic_analysis(diag["t"], eta_j)
        int_tr[j] = float(eta_j.max() - eta_j.min())
        for name in constituent_names:
            rows.append({
                "x_km": float(interest_km[j]),
                "constituent": name,
                "amplitude_m": ha[name][0],
                "phase_lag_deg": ha[name][1],
            })
    ha_df = pd.DataFrame(rows)

    int_h0 = int_tr[0] if int_tr[0] > 1e-9 else 1.0
    int_h_h0 = int_tr / int_h0
    summary_df = pd.DataFrame({
        "x_km": interest_km,
        "tidal_range_H_m": int_tr,
        "H_over_H0": int_h_h0,
    })

    # =========================================================
    # Tabs
    # =========================================================
    tab_geom, tab_wl, tab_ha, tab_asym, tab_tr = st.tabs(
        ["Geometry", "Water level", "Harmonic analysis",
         "Asymmetry", "Tidal range"]
    )

    with tab_geom:
        st.subheader("Estuary geometry")
        st.caption(
            f"L = {p['L_EST'] / 1e3:.1f} km · B₀ = {p['B0']:.0f} m · "
            f"b = {p['B_CONV']:.0f} m · h_mouth = {p['H_MOUTH']:.2f} m · "
            f"h_head = {p['H_HEAD']:.2f} m · "
            f"convergence ratio L/b = {p['L_EST'] / p['B_CONV']:.2f}"
        )
        fig = fig_geometry(diag["x_eta"], diag["b_eta"], diag["h0_eta"],
                           interest_x)
        st.pyplot(fig, clear_figure=True)

        geom_df = pd.DataFrame({
            "x_km": diag["x_eta"] / 1e3,
            "width_m": diag["b_eta"],
            "depth_m": diag["h0_eta"],
            "bed_elev_m": -diag["h0_eta"],
        })
        st.download_button(
            "Download geometry CSV",
            df_to_csv_bytes(geom_df),
            file_name="estuary_geometry.csv",
            mime="text/csv",
        )

    with tab_wl:
        st.subheader("Water level at interest points")
        start_date = p.get("START_DATE") if p.get("SIM_MODE") == "Date range" \
            else None
        if start_date is not None:
            st.caption(
                f"Date-range mode: t = 0 → **{start_date}**, "
                f"covering **{p['T_ANALYSIS_DAYS']} d** of analysis after a "
                f"{p['T_SPINUP_DAYS']} d spin-up."
            )
        fig = fig_water_level(diag["t"], interest_eta, interest_x,
                              start_date=start_date)
        st.pyplot(fig, clear_figure=True)

        wl_df = pd.DataFrame({"time_h": diag["t"] / 3600.0})
        if start_date is not None:
            t0 = datetime.combine(start_date, datetime.min.time())
            wl_df.insert(
                0, "datetime",
                [t0 + timedelta(seconds=float(s)) for s in diag["t"]],
            )
        for j in range(n_int):
            wl_df[f"eta_{interest_km[j]:.1f}km_m"] = interest_eta[:, j]
        st.download_button(
            "Download water-level time series CSV",
            df_to_csv_bytes(wl_df),
            file_name="water_level_timeseries_interest_points.csv",
            mime="text/csv",
        )

    with tab_ha:
        st.subheader(
            "Amplitude and phase of every constituent (along the estuary)"
        )
        fig = fig_constituent_profile(profile_x_km, prof_amp, prof_phase,
                                      constituent_names)
        st.pyplot(fig, clear_figure=True)

        st.markdown("**Per interest point** (fitted to η at that station)")
        wide = (
            ha_df.pivot(index="x_km", columns="constituent",
                        values=["amplitude_m", "phase_lag_deg"])
            .reorder_levels([1, 0], axis=1)
            .sort_index(axis=1)
        )
        st.dataframe(wide.style.format("{:.4f}"), use_container_width=True)
        st.download_button(
            "Download harmonic-fit CSV",
            df_to_csv_bytes(ha_df),
            file_name="harmonic_fit_interest_points.csv",
            mime="text/csv",
        )

    with tab_asym:
        st.subheader("Tidal asymmetry change along the estuary")
        st.caption(
            "Statistical skewness of dη/dt is the tidal-duration asymmetry "
            "(positive ⇒ shorter rising tide ⇒ flood-dominant). The harmonic "
            "decomposition shows which constituent triads drive the "
            "asymmetry."
        )
        fig = fig_asymmetry(profile_x_km, sk_stat, sk_pair, sk_mko, sk_triad,
                            sk_total)
        st.pyplot(fig, clear_figure=True)

        asym_df = pd.DataFrame({
            "x_km": profile_x_km,
            "sk_stat_dη_dt": sk_stat,
            "sk_M2_M4": sk_pair,
            "sk_M2_K1_O1": sk_mko,
            "sk_M2_S2_MS4": sk_triad,
            "sk_total": sk_total,
        })
        st.dataframe(asym_df.style.format("{:.5f}"),
                     use_container_width=True)
        st.download_button(
            "Download asymmetry CSV",
            df_to_csv_bytes(asym_df),
            file_name="asymmetry_along_estuary.csv",
            mime="text/csv",
        )

    with tab_tr:
        st.subheader("Tidal range and H/H₀ along the estuary")
        st.caption(
            f"H₀ = mouth tidal range = **{tr_mouth:.3f} m**. "
            f"H = tidal range at the observation location. "
            f"H/H₀ > 1 ⇒ amplification (H > H₀); "
            f"H/H₀ < 1 ⇒ damping (H < H₀); H/H₀ = 1 at the mouth."
        )
        fig = fig_tidal_range(profile_x_km, tr_abs, tr_h_h0)
        st.pyplot(fig, clear_figure=True)

        tr_df = pd.DataFrame({
            "x_km": profile_x_km,
            "tidal_range_H_m": tr_abs,
            "H_over_H0": tr_h_h0,
        })
        st.dataframe(tr_df.style.format(
            {"x_km": "{:.2f}", "tidal_range_H_m": "{:.4f}",
             "H_over_H0": "{:.4f}"}),
            use_container_width=True)

        st.markdown("**At your interest points**")
        st.dataframe(summary_df.style.format(
            {"x_km": "{:.2f}", "tidal_range_H_m": "{:.4f}",
             "H_over_H0": "{:.4f}"}),
            use_container_width=True)

        st.download_button(
            "Download tidal-range CSV",
            df_to_csv_bytes(tr_df),
            file_name="tidal_range_along_estuary.csv",
            mime="text/csv",
        )


def main():
    st.set_page_config(page_title="Tidal Estuary Dashboard",
                       page_icon="🌊", layout="wide")
    st.title("Balikpapan-like Tidal Estuary Dashboard")
    st.markdown(
        "Interactive 1-D nonlinear shallow-water solver forced at the mouth "
        "by **M₂, S₂, K₁, O₁**. Defaults follow `regime_diagram.py`. "
        "Edit the sidebar inputs and press **Run simulation**."
    )

    p = collect_inputs()
    interest_km = parse_interest_km(p["INTEREST_STR"])
    if not interest_km:
        st.warning("Provide at least one interest point.")
        st.stop()
    interest_x = np.clip(np.array(interest_km) * 1e3, 0.0, p["L_EST"])

    profile_x = np.linspace(0.0, p["L_EST"], p["N_PROFILE"])

    col_a, col_b = st.columns([1, 4])
    run = col_a.button("Run simulation", type="primary",
                       use_container_width=True)
    col_b.caption(
        "First run after launch includes a one-off Numba JIT warm-up "
        "(~10–30 s). Subsequent runs reuse the cached kernel."
    )

    if run:
        with st.status("Running 1-D shallow-water solver…",
                       expanded=True) as status:
            status.update(label="Building grid + integrating")
            diag = run_simulation(p, interest_x)
            if not diag["stable"]:
                status.update(label="Simulation unstable — try smaller "
                              "amplitudes or a finer grid.",
                              state="error")
                return
            status.update(label="Sampling along-estuary profile")
            profile = run_simulation(p, profile_x)
            if not profile["stable"]:
                status.update(label="Profile run unstable.",
                              state="error")
                return
            status.update(
                label=(f"Done in {diag['wall'] + profile['wall']:.1f} s "
                       f"(2 runs · max|u| = "
                       f"{max(diag['max_u'], profile['max_u']):.2f} m/s)"),
                state="complete",
            )
        st.session_state["diag"] = diag
        st.session_state["profile"] = profile
        st.session_state["params"] = p

    if "diag" not in st.session_state:
        st.info("Configure parameters in the sidebar and press **Run "
                "simulation** to populate the dashboard. Defaults reproduce "
                "the Balikpapan-like baseline from `regime_diagram.py`.")
        return

    render_outputs(st.session_state["params"],
                   st.session_state["diag"],
                   st.session_state["profile"])


if __name__ == "__main__":
    main()
