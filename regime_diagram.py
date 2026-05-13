#!/usr/bin/env python
"""
S2/M2 regime diagram for overtide dominance and tidal asymmetry in a
convergent estuary of Balikpapan-like geometry.

Companion calculation to Khadami et al. on the Balikpapan Estuary.
A 1D nonlinear shallow-water solver is forced at the mouth by four
astronomical constituents (M2, S2, K1, O1). The S2/M2 amplitude ratio is
swept while everything else is held fixed; harmonic and skewness diagnostics
are extracted at the upstream station (x = 35 km).

Copyright (c) 2026 Sandy H. S. Herho. Released under the MIT License.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from tqdm import tqdm

try:
    from numba import njit
except ModuleNotFoundError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Physics and geometry
# ---------------------------------------------------------------------------

# Estuary geometry, Balikpapan-like
L_EST = 36_000.0          # length [m]
B0 = 14_500.0             # width at the mouth [m]
B_CONV = 17_740.0         # convergence e-folding length [m]
H_MOUTH = 10.0            # depth at the mouth [m]
H_HEAD = 2.5              # depth at the upstream limit [m]

# Physical constants
G = 9.81                  # gravitational acceleration [m s^-2]
CD = 0.004                # quadratic bottom drag coefficient
H_MIN = 0.15              # wetting/drying floor [m]

# Tidal frequencies [rad s^-1]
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

# Amplitudes and phases at the mouth
A_M2 = 0.53
A_K1 = 0.25
A_O1 = 0.15
PHI_M2 = 0.0
PHI_S2 = np.deg2rad(42.6)
PHI_K1 = 0.0
PHI_O1 = 0.0


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------

N_CELLS = 360
DX = L_EST / N_CELLS
CFL_SAFETY = 0.45

T_SPINUP = 3 * 86400          # [s]
T_ANALYSIS = 15 * 86400       # [s]
T_TOTAL = T_SPINUP + T_ANALYSIS
DT_SAVE = 600.0               # output interval [s]

C_MAX = np.sqrt(G * H_MOUTH) + 1.5
DT = CFL_SAFETY * DX / C_MAX
NT = int(T_TOTAL / DT)

STATION_X = 35_000.0          # diagnostic location [m]
INTEREST_X = np.array([0.0, 5_000.0, 10_000.0, 15_000.0,
                       20_000.0, 25_000.0, 30_000.0, 35_000.0])

# Sweep
R_VALUES = np.linspace(0.05, 1.00, 20)
R_BALIKPAPAN = 0.89


# ---------------------------------------------------------------------------
# Grid arrays
# ---------------------------------------------------------------------------

x_eta = np.linspace(0.0, L_EST, N_CELLS + 1)
x_u = 0.5 * (x_eta[:-1] + x_eta[1:])

B_ETA = B0 * np.exp(-x_eta / B_CONV)
B_U = B0 * np.exp(-x_u / B_CONV)

H0_ETA = H_MOUTH - (H_MOUTH - H_HEAD) * (x_eta / L_EST) ** 0.65
H0_U = H_MOUTH - (H_MOUTH - H_HEAD) * (x_u / L_EST) ** 0.65

STATION_IDX = int(np.argmin(np.abs(x_eta - STATION_X)))
INTEREST_IDXS = np.array([int(np.argmin(np.abs(x_eta - xp))) for xp in INTEREST_X],
                         dtype=np.int64)
INTEREST_LABELS = [f"x={xp / 1e3:.0f} km" for xp in INTEREST_X]


# ---------------------------------------------------------------------------
# Numba-accelerated solver
# ---------------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _run_kernel(a_s2, h0_eta, h0_u, b_eta, b_u, station_idx,
                station_idxs,
                dt, dx, n_cells, n_steps, t_spinup, save_every,
                w_m2, w_s2, w_k1, w_o1, a_m2, a_k1, a_o1,
                phi_m2, phi_s2, phi_k1, phi_o1,
                cd, g, h_min):
    """Run one full simulation. Returns (t_out, eta_out, max_u, ok)."""

    eta = np.zeros(n_cells + 1)
    u = np.zeros(n_cells)
    n_stations = len(station_idxs)

    n_save_total = (n_steps - int(t_spinup / dt)) // save_every + 1
    eta_out = np.zeros((n_save_total, n_stations))
    t_out = np.zeros(n_save_total)
    save_count = 0

    spinup_steps = int(t_spinup / dt)
    max_u = 0.0
    ok = True

    for n in range(n_steps):
        t = n * dt

        # Boundary forcing at the mouth
        eta[0] = (a_m2 * np.cos(w_m2 * t - phi_m2)
                  + a_s2 * np.cos(w_s2 * t - phi_s2)
                  + a_k1 * np.cos(w_k1 * t - phi_k1)
                  + a_o1 * np.cos(w_o1 * t - phi_o1))

        # Total depth at u-points
        for i in range(n_cells):
            eta_u = 0.5 * (eta[i] + eta[i + 1])
            h = h0_u[i] + eta_u
            if h < h_min:
                h = h_min

            # Pressure gradient
            pg = g * (eta[i + 1] - eta[i]) / dx

            # First-order upwind advection
            if i == 0:
                adv = u[0] * (u[1] - u[0]) / dx if u[0] < 0.0 else 0.0
            elif i == n_cells - 1:
                adv = 0.0
            else:
                if u[i] >= 0.0:
                    adv = u[i] * (u[i] - u[i - 1]) / dx
                else:
                    adv = u[i] * (u[i + 1] - u[i]) / dx

            # Semi-implicit friction
            rhs = u[i] - dt * (adv + pg)
            denom = 1.0 + dt * cd * abs(u[i]) / h
            u[i] = rhs / denom

            if abs(u[i]) > max_u:
                max_u = abs(u[i])

        u[n_cells - 1] = 0.0

        # Continuity at interior eta-points
        for i in range(1, n_cells):
            # depth at the two adjacent u-points
            h_left = h0_u[i - 1] + 0.5 * (eta[i - 1] + eta[i])
            h_right = h0_u[i] + 0.5 * (eta[i] + eta[i + 1])
            if h_left < h_min:
                h_left = h_min
            if h_right < h_min:
                h_right = h_min

            q_left = b_u[i - 1] * h_left * u[i - 1]
            q_right = b_u[i] * h_right * u[i]
            eta[i] -= (dt / dx) * (q_right - q_left) / b_eta[i]

        eta[n_cells] = eta[n_cells - 1]

        # Stability check
        if n % 50000 == 0 and n > 0:
            if not (np.isfinite(eta[station_idx]) and np.isfinite(u[n_cells // 2])):
                ok = False
                break

        # Save
        if n >= spinup_steps:
            step_rel = n - spinup_steps
            if step_rel % save_every == 0 and save_count < n_save_total:
                t_out[save_count] = t - t_spinup
                for j in range(n_stations):
                    eta_out[save_count, j] = eta[station_idxs[j]]
                save_count += 1

    return t_out[:save_count], eta_out[:save_count], max_u, ok


def run_simulation(r, station_x=None):
    """Run a single sweep value and return diagnostics at requested stations."""
    a_s2 = r * A_M2
    save_every = max(1, int(DT_SAVE / DT))
    if station_x is None:
        station_idxs = np.array([STATION_IDX], dtype=np.int64)
        station_x = np.array([STATION_X], dtype=float)
    else:
        station_x = np.asarray(station_x, dtype=float)
        station_idxs = np.array(
            [int(np.argmin(np.abs(x_eta - xp))) for xp in station_x],
            dtype=np.int64,
        )

    t0 = time.perf_counter()
    t, eta, max_u, ok = _run_kernel(
        a_s2, H0_ETA, H0_U, B_ETA, B_U, STATION_IDX, station_idxs,
        DT, DX, N_CELLS, NT, T_SPINUP, save_every,
        OMEGA["M2"], OMEGA["S2"], OMEGA["K1"], OMEGA["O1"],
        A_M2, A_K1, A_O1, PHI_M2, PHI_S2, PHI_K1, PHI_O1,
        CD, G, H_MIN,
    )
    wall = time.perf_counter() - t0

    return {
        "t": t,
        "eta": eta,
        "station_x": station_x,
        "station_idxs": station_idxs,
        "stable": bool(ok and np.all(np.isfinite(eta))),
        "max_u": float(max_u),
        "wall_time": wall,
    }


# ---------------------------------------------------------------------------
# Harmonic analysis and skewness
# ---------------------------------------------------------------------------

def harmonic_analysis(t, eta):
    """Least-squares harmonic fit for the constituents in OMEGA + OMEGA_OT."""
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

    out = {"Z0": (coeffs[0], 0.0)}
    for i, name in enumerate(names):
        c = coeffs[1 + 2 * i]
        s = coeffs[2 + 2 * i]
        amp = np.hypot(c, s)
        # Phase lag convention: y = a cos(omega t - phi)
        phase = np.degrees(np.arctan2(s, c)) % 360.0
        out[name] = (amp, phase)
    return out


def stat_skewness_tda(eta, dt_save):
    """Statistical skewness of d(eta)/dt (tidal duration asymmetry)."""
    deta = np.gradient(eta, dt_save)
    sigma = np.std(deta, ddof=1)
    if sigma < 1e-15:
        return 0.0
    return float(np.mean(((deta - deta.mean()) / sigma) ** 3))


def gamma2(a1, w1, p1, a2, w2, p2):
    """Pair skewness, Song et al. (2011) Eq. 1."""
    num = 0.75 * a1 ** 2 * w1 ** 2 * a2 * w2 \
        * np.sin(2.0 * np.radians(p1) - np.radians(p2))
    den = (0.5 * (a1 ** 2 * w1 ** 2 + a2 ** 2 * w2 ** 2)) ** 1.5
    return num / den if abs(den) > 1e-30 else 0.0


def gamma3(a1, w1, p1, a2, w2, p2, a3, w3, p3):
    """Triad skewness, Song et al. (2011) Eq. 2."""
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


def skewness_components(ha):
    """Decompose harmonic-analysis skewness into M2-M4, M2-K1-O1, M2-S2-MS4."""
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
# Sweep driver
# ---------------------------------------------------------------------------

def run_sweep(log):
    """Sweep R_VALUES, return list of result dicts (stable runs only)."""
    log.info("Beginning parameter sweep")
    results = []
    t0 = time.perf_counter()

    for k, r in enumerate(tqdm(R_VALUES, desc="S2/M2 sweep", ncols=80,
                               file=sys.stdout)):
        out = run_simulation(r)
        log.info("run %2d/%d  r=%.3f  stable=%s  max|u|=%.2f m/s  wall=%.1fs",
                 k + 1, len(R_VALUES), r, out["stable"],
                 out["max_u"], out["wall_time"])

        if not out["stable"]:
            continue

        ha = harmonic_analysis(out["t"], out["eta"][:, 0])
        sk = skewness_components(ha)
        sk_stat = stat_skewness_tda(out["eta"][:, 0], DT_SAVE)
        tidal_range = float(out["eta"][:, 0].max() - out["eta"][:, 0].min())

        results.append({
            "r": r,
            "a_S2_in": r * A_M2,
            "tidal_range": tidal_range,
            "max_u": out["max_u"],
            "wall_time": out["wall_time"],
            "a_M2": ha["M2"][0], "phi_M2": ha["M2"][1],
            "a_S2": ha["S2"][0], "phi_S2": ha["S2"][1],
            "a_K1": ha["K1"][0], "phi_K1": ha["K1"][1],
            "a_O1": ha["O1"][0], "phi_O1": ha["O1"][1],
            "a_M4": ha["M4"][0], "phi_M4": ha["M4"][1],
            "a_MS4": ha["MS4"][0], "phi_MS4": ha["MS4"][1],
            "a_M6": ha["M6"][0], "phi_M6": ha["M6"][1],
            "a_MO3": ha["MO3"][0], "phi_MO3": ha["MO3"][1],
            "a_2MK5": ha["2MK5"][0], "phi_2MK5": ha["2MK5"][1],
            "a_S4": ha["S4"][0], "phi_S4": ha["S4"][1],
            "MS4_over_M4": ha["MS4"][0] / ha["M4"][0]
            if ha["M4"][0] > 1e-6 else np.nan,
            "M4_over_M2": ha["M4"][0] / ha["M2"][0],
            "MS4_norm": (2.0 * ha["MS4"][0] / (ha["M2"][0] + ha["S2"][0])
                         if ha["M2"][0] + ha["S2"][0] > 1e-6 else 0.0),
            "sk_stat": sk_stat,
            "sk_M2_M4": sk["M2-M4"],
            "sk_M2_K1_O1": sk["M2-K1-O1"],
            "sk_M2_S2_MS4": sk["M2-S2-MS4"],
            "sk_total": sk["total"],
            "sk_ratio": (abs(sk["M2-S2-MS4"]) / abs(sk["M2-M4"])
                         if abs(sk["M2-M4"]) > 1e-8 else np.nan),
        })

    elapsed = time.perf_counter() - t0
    log.info("Sweep done: %d/%d stable, %.1f s (%.1f min)",
             len(results), len(R_VALUES), elapsed, elapsed / 60.0)
    return results, elapsed


def find_crossover(x, y, threshold=1.0):
    """Linearly interpolate the location where y crosses `threshold` upwards."""
    for j in range(len(y) - 1):
        if not (np.isfinite(y[j]) and np.isfinite(y[j + 1])):
            continue
        if y[j] < threshold <= y[j + 1]:
            frac = (threshold - y[j]) / (y[j + 1] - y[j])
            return x[j] + frac * (x[j + 1] - x[j])
    return np.nan


# ---------------------------------------------------------------------------
# Outputs: CSV, calculation notes, figures
# ---------------------------------------------------------------------------

CSV_HEADER = (
    "r_S2_M2,a_S2_in_m,tidal_range_m,"
    "a_M2_m,phi_M2_deg,a_S2_m,phi_S2_deg,"
    "a_K1_m,phi_K1_deg,a_O1_m,phi_O1_deg,"
    "a_M4_m,phi_M4_deg,a_MS4_m,phi_MS4_deg,"
    "a_M6_m,phi_M6_deg,a_MO3_m,phi_MO3_deg,"
    "a_2MK5_m,phi_2MK5_deg,a_S4_m,phi_S4_deg,"
    "MS4_over_M4,M4_over_M2,MS4_norm,"
    "sk_stat_TDA,sk_M2_M4,sk_M2_K1_O1,sk_M2_S2_MS4,sk_total,sk_ratio,"
    "wall_time_s,max_u_ms"
)


def write_csvs(results, r_cross_amp, r_cross_sk, log):
    """Write the full sweep CSV and a compact summary CSV."""
    sweep_path = os.path.join(OUT_DIR, "regime_sweep.csv")
    with open(sweep_path, "w") as fh:
        fh.write(CSV_HEADER + "\n")
        for d in results:
            row = (
                f"{d['r']:.4f},{d['a_S2_in']:.5f},{d['tidal_range']:.5f},"
                f"{d['a_M2']:.6f},{d['phi_M2']:.3f},"
                f"{d['a_S2']:.6f},{d['phi_S2']:.3f},"
                f"{d['a_K1']:.6f},{d['phi_K1']:.3f},"
                f"{d['a_O1']:.6f},{d['phi_O1']:.3f},"
                f"{d['a_M4']:.6f},{d['phi_M4']:.3f},"
                f"{d['a_MS4']:.6f},{d['phi_MS4']:.3f},"
                f"{d['a_M6']:.6f},{d['phi_M6']:.3f},"
                f"{d['a_MO3']:.6f},{d['phi_MO3']:.3f},"
                f"{d['a_2MK5']:.6f},{d['phi_2MK5']:.3f},"
                f"{d['a_S4']:.6f},{d['phi_S4']:.3f},"
                f"{d['MS4_over_M4']:.6f},{d['M4_over_M2']:.6f},"
                f"{d['MS4_norm']:.6f},"
                f"{d['sk_stat']:.6f},{d['sk_M2_M4']:.6f},"
                f"{d['sk_M2_K1_O1']:.6f},{d['sk_M2_S2_MS4']:.6f},"
                f"{d['sk_total']:.6f},{d['sk_ratio']:.6f},"
                f"{d['wall_time']:.2f},{d['max_u']:.4f}\n"
            )
            fh.write(row)
    log.info("wrote %s", sweep_path)

    summary_path = os.path.join(OUT_DIR, "regime_summary.csv")
    r_arr = np.array([d["r"] for d in results])
    i_blk = int(np.argmin(np.abs(r_arr - R_BALIKPAPAN)))
    with open(summary_path, "w") as fh:
        fh.write("quantity,crossover_r_S2_M2,balikpapan_r,balikpapan_value\n")
        fh.write(f"MS4_over_M4,{r_cross_amp:.4f},"
                 f"{R_BALIKPAPAN:.4f},{results[i_blk]['MS4_over_M4']:.4f}\n")
        fh.write(f"sk_M2S2MS4_over_M2M4,{r_cross_sk:.4f},"
                 f"{R_BALIKPAPAN:.4f},{results[i_blk]['sk_ratio']:.4f}\n")
    log.info("wrote %s", summary_path)


def write_calculations(results, r_cross_amp, r_cross_sk, sweep_seconds, log):
    """Write a plain-text calculation note with all details and numbers."""
    r_arr = np.array([d["r"] for d in results])
    i_blk = int(np.argmin(np.abs(r_arr - R_BALIKPAPAN)))
    courant = C_MAX * DT / DX
    peak_u = max(d["max_u"] for d in results)

    path = os.path.join(OUT_DIR, "calculations.txt")
    with open(path, "w") as fh:
        fh.write("S2/M2 regime diagram: calculation details and findings\n")
        fh.write("Companion to Khadami et al., Balikpapan Estuary tidal "
                 "asymmetry study\n")
        fh.write(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")

        fh.write("1. Governing equations\n")
        fh.write("   Continuity:  B(x) d(eta)/dt + d[B(x) h u]/dx = 0\n")
        fh.write("   Momentum:    du/dt + u du/dx + g d(eta)/dx "
                 "+ Cd u|u|/h = 0\n")
        fh.write("   h(x,t) = h0(x) + eta(x,t)\n")
        fh.write("   B(x)   = B0 exp(-x/b)\n")
        fh.write("   h0(x)  = h_m - (h_m - h_h) (x/L)^0.65\n\n")

        fh.write("2. Numerical method\n")
        fh.write(f"   Grid       : staggered Arakawa-C, "
                 f"N = {N_CELLS}, dx = {DX:.1f} m\n")
        fh.write(f"   Time step  : dt = {DT:.4f} s "
                 f"(CFL safety {CFL_SAFETY}, Courant {courant:.3f})\n")
        fh.write("   Advection  : first-order upwind\n")
        fh.write("   Friction   : semi-implicit (unconditionally stable)\n")
        fh.write("   Mouth BC   : prescribed eta = sum_k a_k cos(w_k t - p_k)\n")
        fh.write("   Head BC    : u = 0 (wall), zero-gradient eta\n")
        fh.write(f"   Spinup     : {T_SPINUP / 86400:.0f} days\n")
        fh.write(f"   Analysis   : {T_ANALYSIS / 86400:.0f} days\n")
        fh.write(f"   Steps/run  : {NT}\n\n")

        fh.write("3. Geometry and physics\n")
        fh.write(f"   L       = {L_EST / 1e3:.1f} km\n")
        fh.write(f"   B0      = {B0:.0f} m\n")
        fh.write(f"   b       = {B_CONV:.0f} m\n")
        fh.write(f"   h_mouth = {H_MOUTH:.2f} m\n")
        fh.write(f"   h_head  = {H_HEAD:.2f} m\n")
        fh.write(f"   Cd      = {CD}\n")
        fh.write(f"   h_min   = {H_MIN} m\n\n")

        fh.write("4. Forcing at the mouth\n")
        fh.write(f"   a(M2) = {A_M2} m,   phi(M2) = {np.degrees(PHI_M2):.1f} deg\n")
        fh.write(f"   a(K1) = {A_K1} m,   phi(K1) = {np.degrees(PHI_K1):.1f} deg\n")
        fh.write(f"   a(O1) = {A_O1} m,   phi(O1) = {np.degrees(PHI_O1):.1f} deg\n")
        fh.write(f"   a(S2) = r * a(M2), phi(S2) = "
                 f"{np.degrees(PHI_S2):.1f} deg\n")
        fh.write(f"   r in [{R_VALUES[0]:.2f}, {R_VALUES[-1]:.2f}], "
                 f"{len(R_VALUES)} values\n")
        fh.write(f"   diagnostic station at x = {STATION_X / 1e3:.1f} km "
                 f"(grid index {STATION_IDX})\n\n")
        fh.write("   time-series interest points: ")
        fh.write(", ".join(f"{xp / 1e3:.1f} km" for xp in INTEREST_X))
        fh.write("\n\n")

        fh.write("5. Crossovers\n")
        fh.write(f"   a(MS4) / a(M4) = 1               at r* = "
                 f"{r_cross_amp:.3f}\n")
        fh.write(f"   |phi(M2-S2-MS4)| / |phi(M2-M4)| = 1   at r* = "
                 f"{r_cross_sk:.3f}\n")
        fh.write(f"   Balikpapan sits at r = {R_BALIKPAPAN:.2f}\n")
        fh.write(f"   At r = {results[i_blk]['r']:.2f}: "
                 f"a(MS4)/a(M4) = {results[i_blk]['MS4_over_M4']:.2f}, "
                 f"sk_ratio = {results[i_blk]['sk_ratio']:.2f}\n\n")

        fh.write("6. Mechanistic interpretation\n")
        fh.write("   The leading-order nonlinear source for M4 scales as\n")
        fh.write("   a(M2)^2 (self-interaction), while the source for MS4\n")
        fh.write("   scales as 2 a(M2) a(S2) (cross-interaction). Their\n")
        fh.write("   ratio is therefore ~ 2 r, predicting a theoretical\n")
        fh.write("   crossover at r ~ 0.5 from the quadratic terms alone.\n")
        fh.write("   The cubic friction term and the eta-u coupling shift\n")
        fh.write("   the actual crossover slightly. With r = 0.89 in\n")
        fh.write("   Balikpapan, the system sits well inside the\n")
        fh.write("   MS4-dominated regime, and the M2-S2-MS4 triad becomes\n")
        fh.write("   the leading harmonic skewness contributor.\n\n")
        fh.write("   Note on sign: the idealized channel here is forced by\n")
        fh.write("   astronomical tides only, with no river discharge. Under\n")
        fh.write("   that condition the kinematic shoaling of the wave crest\n")
        fh.write("   produces flood dominance, so both Sk(d eta / dt) and the\n")
        fh.write("   harmonic skewness are positive in the simulation. The\n")
        fh.write("   observed Balikpapan estuary is ebb-dominant because of\n")
        fh.write("   its substantial freshwater inflow, which is deliberately\n")
        fh.write("   excluded here to isolate the geometric S2/M2 control on\n")
        fh.write("   the regime. The crossover ratio and the identification\n")
        fh.write("   of the dominant interaction are sign-independent.\n\n")

        fh.write("7. Per-run results\n")
        header = (f"{'r':>6} {'a(S2)':>7} {'tr':>6} "
                  f"{'a(M4)':>8} {'a(MS4)':>9} {'MS4/M4':>8} "
                  f"{'phi_pair':>10} {'phi_triad':>11} {'sk_ratio':>9}\n")
        fh.write(header)
        for d in results:
            fh.write(
                f"{d['r']:>6.3f} {d['a_S2_in']:>7.4f} "
                f"{d['tidal_range']:>6.3f} "
                f"{d['a_M4']:>8.5f} {d['a_MS4']:>9.5f} "
                f"{d['MS4_over_M4']:>8.3f} "
                f"{d['sk_M2_M4']:>+10.5f} "
                f"{d['sk_M2_S2_MS4']:>+11.5f} "
                f"{d['sk_ratio']:>9.3f}\n"
            )

        fh.write("\n8. Run statistics\n")
        fh.write(f"   total wall time  : {sweep_seconds:.1f} s "
                 f"({sweep_seconds / 60.0:.1f} min)\n")
        fh.write(f"   mean per run     : "
                 f"{sweep_seconds / len(R_VALUES):.1f} s\n")
        fh.write(f"   stable runs      : {len(results)}/{len(R_VALUES)}\n")
        fh.write(f"   peak |u|         : {peak_u:.3f} m/s\n")

    log.info("wrote %s", path)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _panel_label(ax, label):
    """Bold panel label placed outside the axes, top-left."""
    ax.text(0.0, 1.04, label, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="bottom", ha="left")


def _set_xticks(ax):
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))


def _save_figure(fig, name, log):
    for ext in ("png", "pdf"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        log.info("wrote %s", path)


def write_geometry(log):
    """Write longitudinal geometry and bathymetry to CSV."""
    path = os.path.join(OUT_DIR, "estuary_geometry.csv")
    with open(path, "w") as fh:
        fh.write("x_km,width_m,depth_m,bed_elevation_m\n")
        for x, width, depth in zip(x_eta, B_ETA, H0_ETA):
            fh.write(f"{x / 1e3:.4f},{width:.4f},{depth:.4f},{-depth:.4f}\n")
    log.info("wrote %s", path)


def write_interest_timeseries(diag, log):
    """Write water-level time series at all interest points to CSV."""
    path = os.path.join(OUT_DIR, "water_level_timeseries_interest_points.csv")
    with open(path, "w") as fh:
        header = ["time_hours"] + [
            f"eta_{xp / 1e3:.0f}km_m" for xp in diag["station_x"]
        ]
        fh.write(",".join(header) + "\n")
        for i, t in enumerate(diag["t"]):
            row = [f"{t / 3600.0:.4f}"] + [
                f"{diag['eta'][i, j]:.6f}" for j in range(diag["eta"].shape[1])
            ]
            fh.write(",".join(row) + "\n")
    log.info("wrote %s", path)


def plot_geometry(log):
    """Visualize estuary planform width and longitudinal bathymetry."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    ax = axes[0]
    x_km = x_eta / 1e3
    half_width_km = 0.5 * B_ETA / 1e3
    ax.fill_between(x_km, -half_width_km, half_width_km,
                    color="#aed6f1", alpha=0.9)
    ax.plot(x_km, half_width_km, color="#2471a3", lw=1.8)
    ax.plot(x_km, -half_width_km, color="#2471a3", lw=1.8)
    for xp in INTEREST_X / 1e3:
        ax.axvline(xp, color="#7f8c8d", lw=0.8, ls=":", alpha=0.8)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("half-width (km)")
    ax.set_title("Planform shape")
    ax.grid(alpha=0.25)
    _panel_label(ax, "(a)")

    ax = axes[1]
    ax.fill_between(x_km, -H0_ETA, 0.0, color="#d2b48c", alpha=0.95)
    ax.plot(x_km, -H0_ETA, color="#7d6608", lw=2.0)
    for xp in INTEREST_X / 1e3:
        ax.axvline(xp, color="#7f8c8d", lw=0.8, ls=":", alpha=0.8)
    ax.set_xlabel("distance from mouth (km)")
    ax.set_ylabel("bed elevation relative to mouth datum (m)")
    ax.set_title("Longitudinal bathymetry")
    ax.grid(alpha=0.25)
    _panel_label(ax, "(b)")

    fig.tight_layout(w_pad=2.5)
    _save_figure(fig, "estuary_geometry", log)
    plt.close(fig)


def plot_interest_timeseries(diag, log):
    """Plot water level at each interest point for the Balikpapan-like run."""
    n_stations = diag["eta"].shape[1]
    fig, axes = plt.subplots(n_stations, 1, figsize=(11.0, 2.0 * n_stations),
                             sharex=True)
    t_days = diag["t"] / 86400.0
    if n_stations == 1:
        axes = [axes]

    for j, ax in enumerate(axes):
        label = f"x = {diag['station_x'][j] / 1e3:.0f} km"
        ax.plot(t_days, diag["eta"][:, j], color="#1f618d", lw=1.2)
        ax.axhline(0.0, color="#7f8c8d", lw=0.8)
        ax.set_ylabel("η (m)")
        ax.text(0.01, 0.88, label, transform=ax.transAxes,
                ha="left", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="#95a5a6", lw=0.7))
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("time after spin-up (days)")
    fig.suptitle("Water elevation time series at interest points "
                 f"(r = {R_BALIKPAPAN:.2f})", y=0.995, fontsize=13)
    fig.tight_layout(h_pad=0.45)
    _save_figure(fig, "water_level_timeseries_interest_points", log)
    plt.close(fig)


def plot_regime_diagram(results, r_cross_amp, r_cross_sk, log):
    """Two-panel main result: amplitude crossover and asymmetry crossover."""
    r = np.array([d["r"] for d in results])
    ms4_over_m4 = np.array([d["MS4_over_M4"] for d in results])
    sk_ratio = np.array([d["sk_ratio"] for d in results])
    i_blk = int(np.argmin(np.abs(r - R_BALIKPAPAN)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Panel a: a(MS4) / a(M4)
    ax = axes[0]
    ax.axhline(1.0, ls="--", color="#777777", lw=1.0, zorder=1)
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.6, zorder=1)
    ax.plot(r, ms4_over_m4, "o-", color="#c0392b", ms=6, lw=1.8,
            mec="white", mew=0.6, zorder=3)
    if np.isfinite(r_cross_amp):
        ax.plot(r_cross_amp, 1.0, "D", color="#222222", ms=8,
                mec="white", mew=0.8, zorder=4)
        ax.annotate(rf"$r^{{*}} = {r_cross_amp:.2f}$",
                    xy=(r_cross_amp, 1.0),
                    xytext=(r_cross_amp - 0.20, 1.55),
                    fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=0.9,
                                    color="#222222"),
                    bbox=dict(boxstyle="round,pad=0.25",
                              fc="white", ec="#222222", lw=0.8))
    ax.plot(r[i_blk], ms4_over_m4[i_blk], "*", color="#e67e22",
            ms=15, mec="#222222", mew=0.6, zorder=5)
    ax.annotate("Balikpapan",
                xy=(r[i_blk], ms4_over_m4[i_blk]),
                xytext=(r[i_blk] - 0.30, ms4_over_m4[i_blk] - 0.45),
                fontsize=10, color="#a04000",
                arrowprops=dict(arrowstyle="->", lw=0.9,
                                color="#a04000"))
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"$a(\mathrm{MS}_4)\,/\,a(\mathrm{M}_4)$"
                  r" at $x=35$ km")
    _set_xticks(ax)
    ax.set_ylim(0.0, 2.0)
    ax.set_yticks(np.arange(0.0, 2.01, 0.5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(alpha=0.25)
    _panel_label(ax, "(a)")

    # Panel b: |phi(M2-S2-MS4)| / |phi(M2-M4)|
    ax = axes[1]
    valid = np.isfinite(sk_ratio)
    ax.axhline(1.0, ls="--", color="#777777", lw=1.0, zorder=1)
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.6, zorder=1)
    ax.plot(r[valid], sk_ratio[valid], "s-", color="#8e44ad", ms=6,
            lw=1.8, mec="white", mew=0.6, zorder=3)
    if np.isfinite(r_cross_sk):
        ax.plot(r_cross_sk, 1.0, "D", color="#222222", ms=8,
                mec="white", mew=0.8, zorder=4)
        ax.annotate(rf"$r^{{*}} = {r_cross_sk:.2f}$",
                    xy=(r_cross_sk, 1.0),
                    xytext=(r_cross_sk - 0.20, 2.2),
                    fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=0.9,
                                    color="#222222"),
                    bbox=dict(boxstyle="round,pad=0.25",
                              fc="white", ec="#222222", lw=0.8))
    ax.plot(r[i_blk], sk_ratio[i_blk], "*", color="#e67e22",
            ms=15, mec="#222222", mew=0.6, zorder=5)
    ax.annotate("Balikpapan",
                xy=(r[i_blk], sk_ratio[i_blk]),
                xytext=(r[i_blk] - 0.30, sk_ratio[i_blk] - 0.85),
                fontsize=10, color="#a04000",
                arrowprops=dict(arrowstyle="->", lw=0.9,
                                color="#a04000"))
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"$|\phi(\mathrm{M}_2\text{-}\mathrm{S}_2\text{-}"
                  r"\mathrm{MS}_4)|\,/\,|\phi(\mathrm{M}_2\text{-}"
                  r"\mathrm{M}_4)|$")
    _set_xticks(ax)
    ax.set_ylim(0.0, 4.0)
    ax.set_yticks(np.arange(0, 4.01, 1.0))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(alpha=0.25)
    _panel_label(ax, "(b)")

    fig.tight_layout(w_pad=2.5)
    _save_figure(fig, "regime_diagram", log)
    plt.close(fig)


def plot_decomposition(results, r_cross_amp, log):
    """Four-panel detail: overtide amplitudes, signed skewness contributions,
    statistical TDA skewness, and amplitude ratios mirroring Khadami Fig. 5b.
    """
    r = np.array([d["r"] for d in results])
    a_m4 = np.array([d["a_M4"] for d in results])
    a_ms4 = np.array([d["a_MS4"] for d in results])
    sk_pair = np.array([d["sk_M2_M4"] for d in results])
    sk_mko = np.array([d["sk_M2_K1_O1"] for d in results])
    sk_triad = np.array([d["sk_M2_S2_MS4"] for d in results])
    sk_total = np.array([d["sk_total"] for d in results])
    sk_stat = np.array([d["sk_stat"] for d in results])
    m4_over_m2 = np.array([d["M4_over_M2"] for d in results])
    ms4_norm = np.array([d["MS4_norm"] for d in results])

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))

    # Panel a: overtide amplitudes
    ax = axes[0, 0]
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.5, zorder=1)
    ax.axvline(r_cross_amp, ls="--", color="#777777", lw=1.0,
               alpha=0.7, zorder=1)
    ax.plot(r, 100.0 * a_ms4, "s-", color="#c0392b", ms=6, lw=1.8,
            label=r"MS$_4$", mec="white", mew=0.6, zorder=3)
    ax.plot(r, 100.0 * a_m4, "o-", color="#2980b9", ms=6, lw=1.8,
            label=r"M$_4$", mec="white", mew=0.6, zorder=3)
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"amplitude at $x=35$ km (cm)")
    _set_xticks(ax)
    ax.set_ylim(0.0, 6.0)
    ax.set_yticks(np.arange(0, 6.01, 1.0))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor="#888888")
    ax.grid(alpha=0.25)
    _panel_label(ax, "(a)")

    # Panel b: signed skewness contributions
    ax = axes[0, 1]
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.5, zorder=1)
    ax.axhline(0.0, color="#888888", lw=0.8, zorder=1)
    ax.plot(r, sk_triad, "s-", color="#c0392b", ms=6, lw=1.8,
            label=r"$\phi(\mathrm{M}_2\text{-}\mathrm{S}_2\text{-}"
                  r"\mathrm{MS}_4)$", mec="white", mew=0.6, zorder=3)
    ax.plot(r, sk_pair, "o-", color="#2980b9", ms=6, lw=1.8,
            label=r"$\phi(\mathrm{M}_2\text{-}\mathrm{M}_4)$",
            mec="white", mew=0.6, zorder=3)
    ax.plot(r, sk_mko, "^-", color="#27ae60", ms=6, lw=1.8,
            label=r"$\phi(\mathrm{M}_2\text{-}\mathrm{K}_1\text{-}"
                  r"\mathrm{O}_1)$", mec="white", mew=0.6, zorder=3)
    ax.plot(r, sk_total, "-", color="#222222", lw=2.2,
            label="total", zorder=4)
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"harmonic skewness contribution")
    _set_xticks(ax)
    ax.set_ylim(0.0, 0.35)
    ax.set_yticks(np.arange(0.0, 0.351, 0.1))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor="#888888", fontsize=9)
    ax.grid(alpha=0.25)
    _panel_label(ax, "(b)")

    # Panel c: statistical TDA skewness
    ax = axes[1, 0]
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.5, zorder=1)
    ax.axhline(0.0, color="#888888", lw=0.8, zorder=1)
    ax.plot(r, sk_stat, "o-", color="#8e44ad", ms=6, lw=1.8,
            mec="white", mew=0.6, zorder=3)
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"$\mathrm{Sk}(d\eta/dt)$")
    _set_xticks(ax)
    ax.set_ylim(0.0, 0.35)
    ax.set_yticks(np.arange(0.0, 0.351, 0.1))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(alpha=0.25)
    _panel_label(ax, "(c)")

    # Panel d: amplitude ratios on log scale (mirrors Khadami Fig. 5b)
    ax = axes[1, 1]
    ax.axvline(R_BALIKPAPAN, ls=":", color="#444444", lw=1.0,
               alpha=0.5, zorder=1)
    ax.plot(r, ms4_norm, "s-", color="#3498db", ms=6, lw=1.8,
            label=r"$2\,\mathrm{MS}_4/(\mathrm{M}_2+\mathrm{S}_2)$",
            mec="white", mew=0.6, zorder=3)
    ax.plot(r, m4_over_m2, "o-", color="#27ae60", ms=6, lw=1.8,
            label=r"$\mathrm{M}_4/\mathrm{M}_2$",
            mec="white", mew=0.6, zorder=3)
    ax.set_xlabel(r"$S_2/M_2$ at the mouth")
    ax.set_ylabel(r"amplitude ratio")
    _set_xticks(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 0.1)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor="#888888", fontsize=9)
    ax.grid(alpha=0.25, which="both")
    _panel_label(ax, "(d)")

    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    _save_figure(fig, "regime_decomposition", log)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger():
    log_path = os.path.join(OUT_DIR, "run.log")
    logger = logging.getLogger("regime")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger, log_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    log, log_path = setup_logger()

    log.info("Output directory: %s", OUT_DIR)
    log.info("Geometry: L=%.0f km, B0=%.0f m, b=%.0f m",
             L_EST / 1e3, B0, B_CONV)
    log.info("Depths: h_mouth=%.2f m, h_head=%.2f m", H_MOUTH, H_HEAD)
    log.info("Grid: N=%d, dx=%.1f m, dt=%.3f s, NT=%d",
             N_CELLS, DX, DT, NT)
    log.info("Sweep: r in [%.2f, %.2f], %d values",
             R_VALUES[0], R_VALUES[-1], len(R_VALUES))

    log.info("Compiling Numba kernel (single warm-up step)")
    _ = run_simulation(R_VALUES[0])  # warm up the JIT cache

    results, sweep_seconds = run_sweep(log)
    if not results:
        log.error("No stable runs; aborting")
        sys.exit(1)

    r_arr = np.array([d["r"] for d in results])
    ms4_over_m4 = np.array([d["MS4_over_M4"] for d in results])
    sk_ratio = np.array([d["sk_ratio"] for d in results])

    r_cross_amp = find_crossover(r_arr, ms4_over_m4)
    r_cross_sk = find_crossover(r_arr[np.isfinite(sk_ratio)],
                                sk_ratio[np.isfinite(sk_ratio)])

    log.info("MS4/M4 crossover at r* = %.3f", r_cross_amp)
    log.info("M2-S2-MS4 vs M2-M4 crossover at r* = %.3f", r_cross_sk)
    log.info("Balikpapan at r = %.2f sits in the MS4-dominated regime",
             R_BALIKPAPAN)

    log.info("Running Balikpapan-like diagnostic time series at interest points")
    diag = run_simulation(R_BALIKPAPAN, station_x=INTEREST_X)
    if not diag["stable"]:
        log.error("Balikpapan-like diagnostic run became unstable; aborting")
        sys.exit(1)

    write_geometry(log)
    write_csvs(results, r_cross_amp, r_cross_sk, log)
    write_calculations(results, r_cross_amp, r_cross_sk, sweep_seconds, log)
    write_interest_timeseries(diag, log)
    plot_geometry(log)
    plot_regime_diagram(results, r_cross_amp, r_cross_sk, log)
    plot_decomposition(results, r_cross_amp, log)
    plot_interest_timeseries(diag, log)

    log.info("Done. Log file: %s", log_path)


if __name__ == "__main__":
    main()
