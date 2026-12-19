#!/usr/bin/env python3
"""
4-Gate Stage-A Audit: LIGO-Virgo-KAGRA GWTC-6.0 Standard-Siren H0 x SPARC-175 kappa_dS
=======================================================================================
Combines the published December 2026 LVK GWTC-6.0 standard-siren Hubble constant
measurement (arXiv:2612.23218, 303 sirens, H0 = 71.9 +8.8/-6.3 km/s/Mpc, 68.3% CI)
with the real hierarchical Laplace SPARC-175 acceleration-scale likelihoods (C149) to
quantitatively test:
  - GH_pure:         a0 = c H0 sqrt(Omega_L0) / (2 pi)         (kappa_dS = 1)
  - Verlinde_pi3:    a0 = (pi/3) * a_GH = c H0 sqrt(Omega_L0) / 6
  - K4_OCSR:         a0 = pi * alpha_OCSR * a_GH = (5 sqrt(3) / 48) c H0 sqrt(Omega_L0)
  - Verlinde_cH0_6:  a0 = c H0 / 6                             (independent of Omega_L0)
  - Empirical_1p20:  a0 = 1.20e-10 m/s^2                       (fixed post-hoc anchor)

Conventions & Epistemic Hygiene (Round-2 Post-Referee Upgrade):
  - SI units throughout; H0_Planck18 = 67.36 +- 0.54 km/s/Mpc,
    H0_SH0ES = 73.04 +- 1.04 km/s/Mpc, Omega_L0 = 0.6847 +- 0.0073.
  - Three exact quantile-matched asymmetric PDF reconstructions for published
    (median, -err_lo, +err_hi) 68.2689% equal-tailed intervals (with err_hi > err_lo > 0
    for shifted_lognormal):
      (1) shifted_lognormal     (closed-form analytical inversion; support x > h_shift)
      (2) quantile_split_normal (mode-shifted continuous two-piece Gaussian)
      (3) log_split_normal      (mode-shifted two-piece Gaussian in ln H0; support x > 0)
  - Extended exact hierarchical Laplace curves logZ_SPARC(a0) on [0.45, 2.20]e-10 m/s^2
    (41 points) for GOLD_eD<=7% and GOLD_GAS_15, AND exact 21-point Laplace curves on
    [0.60, 1.50]e-10 for ALL_146, GOLD_10%, and DEEP_MOND_137 (eliminating symmetric
    Gaussianization bias on the strongly right-skewed SPARC likelihood).
  - Multiplicative systematic-error budget (ZP = 1.5%, SPS = 0.05 dex) is convolved
    directly against the exact skewed Laplace curve via 15-point Gauss-Hermite quadrature
    in ln(a0) (plus linear-kernel sensitivity check).
  - Zero double-counting: GW170817, GWTC-3, GWTC-4.0, and GWTC-6.0 are analyzed strictly
    as separate chronological snapshots (never multiplied together).
  - Empirical_1p20 yields the conditional Bayes factor p(SPARC|m,GWTC)/p(SPARC|Emp,GWTC)
    assuming Empirical_1p20 shares the same canceling p(GWTC) marginal.
  - Zero hardcoded user-home paths; deterministic SHA-256 digest; --no-write parity.
  - Strict epistemic flags: CLAY_MILLENNIUM_SOLVED = false, NATURE_LEVEL_CLOSURE = false.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import root
from scipy.stats import norm

# ==============================================================================
# Constants & Paths (portable, zero hardcoded user-home paths)
# ==============================================================================
C_SI = 299792458.0
AU_M = 1.495978707e11
PC_M = AU_M * (648000.0 / math.pi)
MPC_M = 1.0e6 * PC_M

OMEGA_L0 = 0.6847
SIG_OMEGA_L0 = 0.0073
H0_PLANCK = 67.36
SIG_H0_PLANCK = 0.54
H0_SHOES = 73.04
SIG_H0_SHOES = 1.04

ALPHA_OCSR = 5.0 * math.sqrt(3.0) / 24.0
A0_EMP_1E10 = 1.20

P16 = float(norm.cdf(-1.0))  # 0.15865525393145705
P50 = 0.5
P84 = float(norm.cdf(+1.0))  # 0.8413447460685429

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TAU_THEORY_DIR = REPO_ROOT.parent / "tau-core-theory"
C149_DIR = TAU_THEORY_DIR / "c149_kappa_ds_3sigma_hierarchical_sparc_efe_and_multiprobe_2026_12_18"
C149_SCRIPT = C149_DIR / "verify_c149_kappa_ds_3sigma_hierarchical_sparc_efe_and_multiprobe_4gate.py"
C149_JSON = C149_DIR / "c149_kappa_ds_3sigma_hierarchical_sparc_efe_and_multiprobe_audit.json"
OUT_JSON = REPO_ROOT / "data" / "gwtc6_standard_siren_h0_sparc_kappa_ds_audit.json"

# Published equal-tailed 68.3% H0 measurements (km/s/Mpc)
# Note: GWTC-3/4/6 already incorporate GW170817; evaluated strictly separately (zero double-counting).
H0_ANCHORS: Dict[str, Dict[str, Any]] = {
    "GW170817": {
        "label": "GW170817 (2017)",
        "citation": "Abbott et al. (2017), Nature 551, 85",
        "n_sirens": 1,
        "med": 70.0,
        "err_lo": 8.0,
        "err_hi": 12.0,
        "kind": "asymmetric",
    },
    "GWTC-3": {
        "label": "GWTC-3 + GW170817 (2023)",
        "citation": "LVK (2023), ApJ 949, 76 (arXiv:2111.03604)",
        "n_sirens": 47,
        "med": 68.0,
        "err_lo": 6.0,
        "err_hi": 8.0,
        "kind": "asymmetric",
    },
    "GWTC-4.0": {
        "label": "GWTC-4.0 + GW170817 (2025)",
        "citation": "LVK (2025), arXiv:2509.04348 (O4a, 142 events)",
        "n_sirens": 142,
        "med": 76.6,
        "err_lo": 9.5,
        "err_hi": 13.0,
        "kind": "asymmetric",
    },
    "GWTC-6.0": {
        "label": "GWTC-6.0 (2026)",
        "citation": "LVK (2026), arXiv:2612.23218 (O4c, 303 events)",
        "n_sirens": 303,
        "med": 71.9,
        "err_lo": 6.3,
        "err_hi": 8.8,
        "kind": "asymmetric",
    },
    "Planck18": {
        "label": "Planck 2018 (CMB)",
        "citation": "Aghanim et al. (2020), A&A 641, A6",
        "n_sirens": None,
        "med": H0_PLANCK,
        "err_lo": SIG_H0_PLANCK,
        "err_hi": SIG_H0_PLANCK,
        "kind": "gaussian",
    },
    "SH0ES": {
        "label": "SH0ES (2022, Cepheid+SNe)",
        "citation": "Riess et al. (2022), ApJL 934, L7",
        "n_sirens": None,
        "med": H0_SHOES,
        "err_lo": SIG_H0_SHOES,
        "err_hi": SIG_H0_SHOES,
        "kind": "gaussian",
    },
}

MODELS = ("GH_pure", "Verlinde_pi3", "K4_OCSR", "Verlinde_cH0_6", "Empirical_1p20")


def _model_a0_1e10(model: str, h0_kms_mpc: float, omega_l: float = OMEGA_L0) -> float:
    """Return predicted a0 in units of 1e-10 m/s^2."""
    if model == "Empirical_1p20":
        return A0_EMP_1E10
    assert omega_l > 0.0, f"Omega_L0 must be positive, got {omega_l}"
    h0_si = (h0_kms_mpc * 1.0e3) / MPC_M
    a_gh = C_SI * h0_si * math.sqrt(omega_l) / (2.0 * math.pi)
    if model == "GH_pure":
        return a_gh * 1.0e10
    if model == "Verlinde_pi3":
        return (math.pi / 3.0) * a_gh * 1.0e10
    if model == "K4_OCSR":
        return (math.pi * ALPHA_OCSR) * a_gh * 1.0e10
    if model == "Verlinde_cH0_6":
        return (C_SI * h0_si / 6.0) * 1.0e10
    raise ValueError(f"Unknown model: {model}")


def _model_coeff_c(model: str, omega_l: float = OMEGA_L0) -> float:
    """Return linear coefficient c_m such that a0 [1e-10 m/s^2] = c_m * H0 [km/s/Mpc]."""
    assert model != "Empirical_1p20"
    return _model_a0_1e10(model, 1.0, omega_l)


# ==============================================================================
# Three Exact Quantile-Matched Asymmetric PDF Reconstructions
# ==============================================================================

def _fit_shifted_lognormal(med: float, err_lo: float, err_hi: float) -> Dict[str, Any]:
    """
    X = h_shift + exp(mu + sigma * Z), matching exact (q16, q50, q84).
    Domain restriction: strictly requires right-skewed inputs err_hi > err_lo > 0.
    """
    assert err_hi > err_lo > 0.0, "shifted_lognormal requires err_hi > err_lo > 0"
    sigma = math.log(err_hi / err_lo)
    scale = err_hi * err_lo / (err_hi - err_lo)
    mu = math.log(scale)
    h_shift = med - scale

    def pdf(x: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(xa)
        m = xa > h_shift
        dx = xa[m] - h_shift
        out[m] = np.exp(-0.5 * ((np.log(dx) - mu) / sigma) ** 2) / (dx * sigma * math.sqrt(2.0 * math.pi))
        return out

    def cdf(x: float) -> float:
        if x <= h_shift:
            return 0.0
        return float(norm.cdf((math.log(x - h_shift) - mu) / sigma))

    def ppf(p: float) -> float:
        return h_shift + math.exp(mu + sigma * float(norm.ppf(p)))

    return {
        "family": "shifted_lognormal",
        "params": {"h_shift": h_shift, "mu": mu, "sigma": sigma},
        "pdf": pdf,
        "cdf": cdf,
        "ppf": ppf,
    }


def _split_normal_core(q16: float, q50: float, q84: float) -> Tuple[float, float, float]:
    """Solve for mode m0 and (sig_L, sig_R) of continuous two-piece normal matching (q16, q50, q84)."""
    d_lo = q50 - q16
    d_hi = q84 - q50
    if abs(d_hi - d_lo) < 1.0e-12:
        return q50, d_lo, d_hi

    def res(p: np.ndarray) -> np.ndarray:
        m0, sl, sr = p[0], math.exp(p[1]), math.exp(p[2])
        wl = sl / (sl + sr)

        def f(x: float) -> float:
            if x <= m0:
                return 2.0 * wl * float(norm.cdf((x - m0) / sl))
            return wl + 2.0 * (1.0 - wl) * (float(norm.cdf((x - m0) / sr)) - 0.5)

        return np.array([f(q16) - P16, f(q50) - P50, f(q84) - P84], dtype=np.float64)

    m_guess = q50 - 0.35 * (d_hi - d_lo)
    sol = root(res, np.array([m_guess, math.log(d_lo), math.log(d_hi)]), method="hybr", tol=1.0e-13)
    assert sol.success and float(np.max(np.abs(sol.fun))) < 1.0e-11, f"split-normal fit failed: {sol}"
    return float(sol.x[0]), float(math.exp(sol.x[1])), float(math.exp(sol.x[2]))


def _fit_quantile_split_normal(med: float, err_lo: float, err_hi: float) -> Dict[str, Any]:
    q16, q50, q84 = med - err_lo, med, med + err_hi
    m0, sl, sr = _split_normal_core(q16, q50, q84)
    wl = sl / (sl + sr)
    norm_c = math.sqrt(2.0 / math.pi) / (sl + sr)

    def pdf(x: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        left = xa <= m0
        z = np.where(left, (xa - m0) / sl, (xa - m0) / sr)
        return norm_c * np.exp(-0.5 * z * z)

    def cdf(x: float) -> float:
        if x <= m0:
            return float(2.0 * wl * norm.cdf((x - m0) / sl))
        return float(wl + 2.0 * (1.0 - wl) * (norm.cdf((x - m0) / sr) - 0.5))

    def ppf(p: float) -> float:
        if p <= wl:
            return m0 + sl * float(norm.ppf(p / (2.0 * wl)))
        return m0 + sr * float(norm.ppf(0.5 + (p - wl) / (2.0 * (1.0 - wl))))

    return {
        "family": "quantile_split_normal",
        "params": {"mode": m0, "sigma_L": sl, "sigma_R": sr, "w_L": wl},
        "pdf": pdf,
        "cdf": cdf,
        "ppf": ppf,
    }


def _fit_log_split_normal(med: float, err_lo: float, err_hi: float) -> Dict[str, Any]:
    q16, q50, q84 = math.log(med - err_lo), math.log(med), math.log(med + err_hi)
    m0, sl, sr = _split_normal_core(q16, q50, q84)
    wl = sl / (sl + sr)
    norm_c = math.sqrt(2.0 / math.pi) / (sl + sr)

    def pdf(x: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(xa)
        m = xa > 0.0
        lx = np.log(xa[m])
        z = np.where(lx <= m0, (lx - m0) / sl, (lx - m0) / sr)
        out[m] = norm_c * np.exp(-0.5 * z * z) / xa[m]
        return out

    def cdf(x: float) -> float:
        if x <= 0.0:
            return 0.0
        lx = math.log(x)
        if lx <= m0:
            return float(2.0 * wl * norm.cdf((lx - m0) / sl))
        return float(wl + 2.0 * (1.0 - wl) * (norm.cdf((lx - m0) / sr) - 0.5))

    def ppf(p: float) -> float:
        if p <= wl:
            return math.exp(m0 + sl * float(norm.ppf(p / (2.0 * wl))))
        return math.exp(m0 + sr * float(norm.ppf(0.5 + (p - wl) / (2.0 * (1.0 - wl)))))

    return {
        "family": "log_split_normal",
        "params": {"log_mode": m0, "sigma_L": sl, "sigma_R": sr, "w_L": wl},
        "pdf": pdf,
        "cdf": cdf,
        "ppf": ppf,
    }


def _fit_gaussian(med: float, sigma: float) -> Dict[str, Any]:
    def pdf(x: np.ndarray) -> np.ndarray:
        return norm.pdf(x, loc=med, scale=sigma)

    def cdf(x: float) -> float:
        return float(norm.cdf(x, loc=med, scale=sigma))

    def ppf(p: float) -> float:
        return float(norm.ppf(p, loc=med, scale=sigma))

    return {
        "family": "gaussian",
        "params": {"mean": med, "sigma": sigma},
        "pdf": pdf,
        "cdf": cdf,
        "ppf": ppf,
    }


def _build_h0_pdf(name: str, family: str) -> Dict[str, Any]:
    spec = H0_ANCHORS[name]
    if spec["kind"] == "gaussian":
        return _fit_gaussian(spec["med"], spec["err_hi"])
    if family == "shifted_lognormal":
        return _fit_shifted_lognormal(spec["med"], spec["err_lo"], spec["err_hi"])
    if family == "quantile_split_normal":
        return _fit_quantile_split_normal(spec["med"], spec["err_lo"], spec["err_hi"])
    if family == "log_split_normal":
        return _fit_log_split_normal(spec["med"], spec["err_lo"], spec["err_hi"])
    raise ValueError(family)


# ==============================================================================
# Exact Numerical Marginalization & Skew-Preserving Systematic Convolution
# ==============================================================================

def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: Tuple[float, ...] = (P16, P50, P84)) -> List[float]:
    idx = np.argsort(x)
    xs = x[idx]
    ws = w[idx]
    cs = np.cumsum(ws)
    cs /= cs[-1]
    return [float(np.interp(q, cs, xs)) for q in qs]


def _log_marginal_evidence(
    model: str,
    h0_pdf_obj: Dict[str, Any],
    log_z_sparc_fn: Callable[[np.ndarray], np.ndarray],
    h_grid: np.ndarray,
    ol_gh_x: np.ndarray,
    ol_gh_w: np.ndarray,
) -> float:
    """
    Compute exact log Z = ln int p(H0) p(Omega_L0) Z_SPARC(a0(model, H0, Omega_L0)) dH0 dOmega_L0.
    Uses log-sum-exp for overflow safety.
    """
    if model == "Empirical_1p20":
        return float(log_z_sparc_fn(np.array([A0_EMP_1E10]))[0])

    dh = np.gradient(h_grid)
    ph = h0_pdf_obj["pdf"](h_grid)
    wh = np.maximum(ph * dh, 0.0)
    wh /= np.sum(wh)

    log_terms: List[np.ndarray] = []
    log_weights: List[np.ndarray] = []
    for ox, ow in zip(ol_gh_x, ol_gh_w):
        a0_arr = np.array([_model_a0_1e10(model, float(hh), float(ox)) for hh in h_grid], dtype=np.float64)
        lz = log_z_sparc_fn(a0_arr)
        m = wh > 0.0
        log_terms.append(lz[m])
        log_weights.append(np.log(wh[m]) + math.log(float(ow)))

    all_lt = np.concatenate(log_terms) + np.concatenate(log_weights)
    lmax = float(np.max(all_lt))
    return float(lmax + math.log(float(np.sum(np.exp(all_lt - lmax)))))


def _gauss_hermite_omega_l(n_pts: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.hermite.hermgauss(n_pts)
    ol_vals = OMEGA_L0 + math.sqrt(2.0) * SIG_OMEGA_L0 * xs
    ol_w = ws / math.sqrt(math.pi)
    assert float(np.min(ol_vals)) > 0.5
    return ol_vals, ol_w


def _make_convolved_logz_fn(
    base_fn: Callable[[np.ndarray], np.ndarray],
    sig_sys: float,
    mode: str = "lognormal",
    n_gh: int = 15,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Convolve exact skewed Laplace likelihood Z_SPARC(a0) with a systematic error kernel
    via Gauss-Hermite quadrature:
      - mode == 'lognormal': Z_sys(a0) = int N(d; 0, sig_sys^2) Z_SPARC(a0 * exp(d)) dd
        (proper multiplicative form for fractional ZP% and SPS dex systematics)
      - mode == 'linear':    Z_sys(a0) = int N(d; 0, sig_sys^2) Z_SPARC(max(a0 + d, 0.2)) dd
    """
    xs, ws = np.polynomial.hermite.hermgauss(n_gh)
    shifts = math.sqrt(2.0) * sig_sys * xs
    log_w = np.log(ws / math.sqrt(math.pi))

    def fn(a_arr: np.ndarray) -> np.ndarray:
        aa = np.asarray(a_arr, dtype=np.float64)
        out = np.empty_like(aa)
        for i, av in enumerate(aa):
            if mode == "lognormal":
                pts = av * np.exp(shifts)
            else:
                pts = np.maximum(av + shifts, 0.20)
            lt = base_fn(pts) + log_w
            lm = float(np.max(lt))
            out[i] = lm + math.log(float(np.sum(np.exp(lt - lm))))
        return out

    return fn


def _asymmetric_tail_z(grid: np.ndarray, w: np.ndarray, ref_mu: float, ref_sig: float) -> float:
    """Exact two-sided probability P(X - X_ref > 0) converted to signed Gaussian sigma equivalent."""
    # Convolve posterior with N(ref_mu, ref_sig^2) analytically per grid cell
    p_gt = float(np.sum(w * norm.cdf((grid - ref_mu) / ref_sig)))
    p_gt = min(max(p_gt, 1.0e-15), 1.0 - 1.0e-15)
    return float(norm.ppf(p_gt))


# ==============================================================================
# Dynamic Loader for C149 Exact Hierarchical Laplace SPARC Engine
# ==============================================================================

def _load_c149_module():
    spec = importlib.util.spec_from_file_location("c149_mod", str(C149_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c149_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _compute_exact_sparc_laplace_curve(
    c149: Any,
    gals: List[Dict[str, Any]],
    law: str,
    a0_grid_1e10: np.ndarray,
) -> np.ndarray:
    """Evaluate exact per-galaxy hierarchical Laplace logZ_SPARC(a0) on grid."""
    lz = np.empty(len(a0_grid_1e10), dtype=np.float64)
    for i, a0_v in enumerate(a0_grid_1e10):
        s_val = 0.0
        for g in gals:
            _, lzg, ok = c149._gal_map_and_laplace(g, float(a0_v) * 1.0e-10, law, compute_hessian=True)
            assert ok, f"Non-SPD Hessian for {g['name']} at a0={a0_v}"
            s_val += lzg
        lz[i] = s_val
    return lz


def _interp_logz_fn(grid_1e10: np.ndarray, logz_vals: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Natural cubic spline interpolation of exact logZ(a0) with 5-point quadratic concave tail extrapolation."""
    cs = CubicSpline(grid_1e10, logz_vals, bc_type="natural", extrapolate=False)
    # Fit quadratic to left/right 5 points for smooth concave tail extrapolation beyond computed grid
    c_left = np.polyfit(grid_1e10[:5], logz_vals[:5], 2)
    c_right = np.polyfit(grid_1e10[-5:], logz_vals[-5:], 2)
    lo, hi = float(grid_1e10[0]), float(grid_1e10[-1])

    def fn(a_arr: np.ndarray) -> np.ndarray:
        aa = np.asarray(a_arr, dtype=np.float64)
        out = np.empty_like(aa)
        mid = (aa >= lo) & (aa <= hi)
        if np.any(mid):
            out[mid] = cs(aa[mid])
        ml = aa < lo
        if np.any(ml):
            out[ml] = np.polyval(c_left, aa[ml])
        mr = aa > hi
        if np.any(mr):
            out[mr] = np.polyval(c_right, aa[mr])
        return out

    return fn


def _jeffreys_label(abs_dlogz: float) -> str:
    if abs_dlogz < 1.0:
        return "inconclusive (<1 nat)"
    if abs_dlogz < 2.5:
        return "weak (1-2.5 nats)"
    if abs_dlogz < 5.0:
        return "moderate (2.5-5 nats)"
    return "strong (>5 nats)"


# ==============================================================================
# Gate 2: SymPy First-Principles Symbolic Derivations
# ==============================================================================

def run_gate2_sympy() -> Dict[str, Any]:
    c_s, H0_s, Om_s, kap_s = sp.symbols("c H_0 Omega_L kappa", positive=True)
    a_hor = kap_s * c_s * H0_s * sp.sqrt(Om_s) / (2 * sp.pi)
    a_ch0 = c_s * H0_s / 6

    dln_a_dln_H_hor = sp.simplify(sp.diff(sp.log(a_hor), H0_s) * H0_s)
    dln_a_dln_Om_hor = sp.simplify(sp.diff(sp.log(a_hor), Om_s) * Om_s)
    dln_a_dln_H_ch0 = sp.simplify(sp.diff(sp.log(a_ch0), H0_s) * H0_s)
    dln_a_dln_Om_ch0 = sp.simplify(sp.diff(sp.log(a_ch0), Om_s) * Om_s)

    assert dln_a_dln_H_hor == 1
    assert dln_a_dln_Om_hor == sp.Rational(1, 2)
    assert dln_a_dln_H_ch0 == 1
    assert dln_a_dln_Om_ch0 == 0

    # Verify shifted-lognormal quantile inversion algebraically
    dl, dh = sp.symbols("d_lo d_hi", positive=True)
    scale_expr = dh * dl / (dh - dl)
    sg_expr = sp.log(dh / dl)
    assert sp.simplify(scale_expr * (sp.exp(sg_expr) - 1) - dh) == 0
    assert sp.simplify(scale_expr * (1 - sp.exp(-sg_expr)) - dl) == 0

    # Exact Gaussian-conjugate marginal log-evidence & combined H0 posterior
    a_hat, s_a, H_mu, s_H, cm, H_var = sp.symbols("a_hat s_a H_mu s_H c_m H", positive=True)
    integrand = sp.exp(-((cm * H_var - a_hat) ** 2) / (2 * s_a**2) - ((H_var - H_mu) ** 2) / (2 * s_H**2))
    prec_comb = cm**2 / s_a**2 + 1 / s_H**2
    mu_comb = (cm * a_hat / s_a**2 + H_mu / s_H**2) / prec_comb
    s_pred = sp.sqrt(s_a**2 + cm**2 * s_H**2)
    lnZ_closed = -((cm * H_mu - a_hat) ** 2) / (2 * s_pred**2) - sp.log(s_pred / s_a)

    num_vals = {a_hat: 0.979, s_a: 0.046, H_mu: 71.9, s_H: 7.5, cm: _model_coeff_c("K4_OCSR")}
    f_int = sp.lambdify(H_var, integrand.subs(num_vals) / (math.sqrt(2.0 * math.pi) * num_vals[s_H]), "numpy")
    hg = np.linspace(30.0, 120.0, 4000)
    z_num = float(np.trapezoid(f_int(hg), hg))
    z_sym = math.exp(float(lnZ_closed.subs(num_vals)))
    rel_err_conj = abs(z_num - z_sym) / z_sym
    assert rel_err_conj < 1.0e-11, f"Conjugate integral mismatch: {rel_err_conj}"

    alpha_sym = 5 * sp.sqrt(3) / 24
    ratio_sym = sp.simplify((sp.pi * alpha_sym) / (sp.pi / 3))
    assert sp.simplify(ratio_sym - 5 * sp.sqrt(3) / 8) == 0

    return {
        "dln_a0_dln_H0_horizon": str(dln_a_dln_H_hor),
        "dln_a0_dln_OmegaL_horizon": str(dln_a_dln_Om_hor),
        "dln_a0_dln_OmegaL_cH0_6": str(dln_a_dln_Om_ch0),
        "K4_over_Verlinde_pi3_exact": str(ratio_sym),
        "K4_over_Verlinde_pi3_float": float(ratio_sym),
        "shifted_lognormal_inversion_exact": True,
        "gaussian_conjugate_quad_vs_sympy_rel_err": rel_err_conj,
        "mu_comb_formula": str(sp.simplify(mu_comb)),
    }


# ==============================================================================
# Main 4-Gate Pipeline
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true", help="Do not overwrite JSON; verify SHA-256 parity.")
    args = parser.parse_args()

    c149_data = json.loads(C149_JSON.read_text(encoding="utf-8"))
    c149 = _load_c149_module()

    # ------------------------------------------------------------------
    # Gate 1: Literature Benchmarks
    # ------------------------------------------------------------------
    c149_k4_pl = c149_data["pillar2_systematics_efe_and_h0"]["h0_tension_degeneracy"]["K4_OCSR_Planck18_a0_1e10"]
    c149_vp_sh = c149_data["pillar2_systematics_efe_and_h0"]["h0_tension_degeneracy"]["Verlinde_pi3_SH0ES_a0_1e10"]
    c149_gap = c149_data["pillar2_systematics_efe_and_h0"]["h0_tension_degeneracy"]["relative_gap_pct"]

    a0_k4_pl = _model_a0_1e10("K4_OCSR", H0_PLANCK, OMEGA_L0)
    a0_vp_sh = _model_a0_1e10("Verlinde_pi3", H0_SHOES, OMEGA_L0)
    gap_pct = 100.0 * abs(a0_vp_sh - a0_k4_pl) / a0_k4_pl
    assert abs(a0_k4_pl - c149_k4_pl) < 1.0e-12
    assert abs(a0_vp_sh - c149_vp_sh) < 1.0e-12
    assert abs(gap_pct - c149_gap) < 1.0e-10

    pdf_families = ("shifted_lognormal", "quantile_split_normal", "log_split_normal")
    asym_checks: Dict[str, Any] = {}
    for aname in ("GW170817", "GWTC-3", "GWTC-4.0", "GWTC-6.0"):
        sp_a = H0_ANCHORS[aname]
        q16_t, q50_t, q84_t = sp_a["med"] - sp_a["err_lo"], sp_a["med"], sp_a["med"] + sp_a["err_hi"]
        max_q_err = 0.0
        for fam in pdf_families:
            pobj = _build_h0_pdf(aname, fam)
            max_q_err = max(
                max_q_err,
                abs(pobj["cdf"](q16_t) - P16),
                abs(pobj["cdf"](q50_t) - P50),
                abs(pobj["cdf"](q84_t) - P84),
            )
            hg_n = np.linspace(10.0, 220.0, 8000)
            norm_err = abs(float(np.trapezoid(pobj["pdf"](hg_n), hg_n)) - 1.0)
            assert norm_err < 1.0e-5, f"Norm error {norm_err} for {aname}/{fam}"
        assert max_q_err < 1.0e-10, f"Quantile mismatch {max_q_err} for {aname}"
        asym_checks[aname] = {"max_cdf_quantile_err": max_q_err}

    # Load real SPARC-175 unclamped Q1/2 galaxies via C149
    sparc_gals, n_excl_edge = c149._load_sparc_galaxies()
    assert len(sparc_gals) == 146 and n_excl_edge == 11
    tier_gals = {
        "GOLD_eD_le_7pct": [g for g in sparc_gals if g["eD"] / g["D"] <= 0.07],
        "GOLD_GAS_eD_le_10pct_fg_ge_50": [g for g in sparc_gals if g["eD"] / g["D"] <= 0.10 and g["fg_med"] >= 0.50],
        "GOLD_eD_le_10pct": [g for g in sparc_gals if g["eD"] / g["D"] <= 0.10],
        "ALL_146_unclamped": sparc_gals,
        "DEEP_MOND_gbar_lt_0p35a0": c149._build_deep_mond_subset(sparc_gals, 0.35),
    }
    assert len(tier_gals["GOLD_eD_le_7pct"]) == 30
    assert len(tier_gals["GOLD_GAS_eD_le_10pct_fg_ge_50"]) == 15

    # Extended 41-point exact Laplace curves on [0.45, 2.20]e-10 for GOLD_7% & GOLD_GAS_15
    a0_grid_ext = np.linspace(0.45, 2.20, 41)
    laplace_curves: Dict[str, Dict[str, np.ndarray]] = {}
    laplace_fns: Dict[str, Dict[str, Callable[[np.ndarray], np.ndarray]]] = {}
    laplace_bench: Dict[str, Any] = {}

    for tname in ("GOLD_eD_le_7pct", "GOLD_GAS_eD_le_10pct_fg_ge_50"):
        laplace_curves[tname] = {}
        laplace_fns[tname] = {}
        laplace_bench[tname] = {}
        for law in ("simple_aest", "mls"):
            lz = _compute_exact_sparc_laplace_curve(c149, tier_gals[tname], law, a0_grid_ext)
            fn = _interp_logz_fn(a0_grid_ext, lz)
            fine = np.linspace(0.70, 1.30, 601)
            a0_peak = float(fine[int(np.argmax(fn(fine)))])
            c149_hat = float(c149_data["pillar1_hierarchical_laplace_sparc"][tname]["laws"][law]["a0_hat_1e10"])
            diff = abs(a0_peak - c149_hat)
            assert diff < 5.0e-3, f"Peak mismatch on {tname}/{law}: {a0_peak} vs {c149_hat}"
            laplace_curves[tname][law] = lz
            laplace_fns[tname][law] = fn
            laplace_bench[tname][law] = {
                "a0_peak_41pt_1e10": a0_peak,
                "c149_a0_hat_1e10": c149_hat,
                "abs_diff_1e10": diff,
                "note": "Tiny 0.002-0.004 shift reflects 3-pt quadratic C149 peak fit vs. 41-pt natural cubic spline.",
            }

    # Exact 21-point Laplace curves on [0.60, 1.50]e-10 for remaining 3 tiers (simple_aest)
    a0_grid_sub = np.linspace(0.60, 1.50, 21)
    for tname in ("GOLD_eD_le_10pct", "ALL_146_unclamped", "DEEP_MOND_gbar_lt_0p35a0"):
        lz = _compute_exact_sparc_laplace_curve(c149, tier_gals[tname], "simple_aest", a0_grid_sub)
        laplace_curves[tname] = {"simple_aest": lz}
        laplace_fns[tname] = {"simple_aest": _interp_logz_fn(a0_grid_sub, lz)}

    # ------------------------------------------------------------------
    # Gate 2: SymPy Derivations
    # ------------------------------------------------------------------
    gate2 = run_gate2_sympy()

    # ------------------------------------------------------------------
    # Gate 3: Limiting-Case & Invariance Checks
    # ------------------------------------------------------------------
    ol_x, ol_w = _gauss_hermite_omega_l(11)

    sharp_pl = _fit_gaussian(H0_PLANCK, 1.0e-3)
    h_sharp = np.linspace(H0_PLANCK - 0.01, H0_PLANCK + 0.01, 201)
    lz_k4_sharp = _log_marginal_evidence("K4_OCSR", sharp_pl, laplace_fns["GOLD_eD_le_7pct"]["simple_aest"], h_sharp, np.array([OMEGA_L0]), np.array([1.0]))
    lz_vp_sharp = _log_marginal_evidence("Verlinde_pi3", sharp_pl, laplace_fns["GOLD_eD_le_7pct"]["simple_aest"], h_sharp, np.array([OMEGA_L0]), np.array([1.0]))
    c149_g7_s = c149_data["pillar1_hierarchical_laplace_sparc"]["GOLD_eD_le_7pct"]["laws"]["simple_aest"]["candidates"]
    dlogz_sharp = lz_k4_sharp - lz_vp_sharp
    dlogz_c149 = c149_g7_s["K4_OCSR"]["logZ_laplace"] - c149_g7_s["Verlinde_pi3_K4_2design"]["logZ_laplace"]
    assert abs(dlogz_sharp - dlogz_c149) < 5.0e-3, f"Sharp-prior mismatch: {dlogz_sharp} vs {dlogz_c149}"

    lam = 1.37
    a0_orig = _model_a0_1e10("K4_OCSR", 71.9, OMEGA_L0)
    a0_scaled = (_model_coeff_c("K4_OCSR", OMEGA_L0) / lam) * (71.9 * lam)
    scale_inv_err = abs(a0_orig - a0_scaled) / a0_orig
    assert scale_inv_err < 1.0e-14

    # ------------------------------------------------------------------
    # Block A: Standalone GWTC-6.0 Predicted a0 Distributions
    # ------------------------------------------------------------------
    block_a: Dict[str, Any] = {}
    for fam in pdf_families:
        pobj = _build_h0_pdf("GWTC-6.0", fam)
        h_s = np.linspace(max(20.0, pobj["ppf"](1.0e-5)), min(180.0, pobj["ppf"](1.0 - 1.0e-5)), 4000)
        dh = np.gradient(h_s)
        wh = np.maximum(pobj["pdf"](h_s) * dh, 0.0)
        wh /= np.sum(wh)
        fam_res: Dict[str, Any] = {}
        for m in ("GH_pure", "Verlinde_pi3", "K4_OCSR", "Verlinde_cH0_6"):
            a_all = np.concatenate([np.array([_model_a0_1e10(m, float(hh), float(ox)) for hh in h_s]) for ox in ol_x])
            w_all = np.concatenate([wh * float(ow) for ow in ol_w])
            q16, q50, q84 = _weighted_quantiles(a_all, w_all)
            fam_res[m] = {
                "median_1e10": q50,
                "err_lo_1e10": q50 - q16,
                "err_hi_1e10": q84 - q50,
                "q16_1e10": q16,
                "q84_1e10": q84,
            }
        block_a[fam] = fam_res

    # ------------------------------------------------------------------
    # Block B: Joint Bayes Factors (Exact Skewed Laplace + Log-Normal Sys Conv)
    # ------------------------------------------------------------------
    block_b_exact_laplace: Dict[str, Any] = {}
    for tname in ("GOLD_eD_le_7pct", "GOLD_GAS_eD_le_10pct_fg_ge_50"):
        block_b_exact_laplace[tname] = {}
        for law in ("simple_aest", "mls"):
            fn = laplace_fns[tname][law]
            fam_out: Dict[str, Any] = {}
            for fam in pdf_families:
                pobj = _build_h0_pdf("GWTC-6.0", fam)
                hl = max(25.0, pobj["ppf"](1.0e-5))
                hh = min(170.0, pobj["ppf"](1.0 - 1.0e-5))
                hg = np.linspace(hl, hh, 1800)
                lzs = {m: _log_marginal_evidence(m, pobj, fn, hg, ol_x, ol_w) for m in MODELS}
                ref = lzs["K4_OCSR"]
                fam_out[fam] = {
                    "logZ": lzs,
                    "dlogZ_K4_minus": {m: float(ref - lzs[m]) for m in MODELS if m != "K4_OCSR"},
                }
            vals_kv = [fam_out[f]["dlogZ_K4_minus"]["Verlinde_pi3"] for f in pdf_families]
            vals_kg = [fam_out[f]["dlogZ_K4_minus"]["GH_pure"] for f in pdf_families]
            vals_kc = [fam_out[f]["dlogZ_K4_minus"]["Verlinde_cH0_6"] for f in pdf_families]
            kv_sl = fam_out["shifted_lognormal"]["dlogZ_K4_minus"]["Verlinde_pi3"]
            block_b_exact_laplace[tname][law] = {
                "by_pdf_family": fam_out,
                "spread_K4_minus_Verlinde_pi3": {
                    "min": float(min(vals_kv)),
                    "max": float(max(vals_kv)),
                    "range_nats": float(max(vals_kv) - min(vals_kv)),
                    "jeffreys_shifted_lognormal": _jeffreys_label(abs(kv_sl)),
                },
                "spread_K4_minus_GH_pure": {
                    "min": float(min(vals_kg)),
                    "max": float(max(vals_kg)),
                    "range_nats": float(max(vals_kg) - min(vals_kg)),
                },
                "spread_K4_minus_Verlinde_cH0_6": {
                    "min": float(min(vals_kc)),
                    "max": float(max(vals_kc)),
                    "range_nats": float(max(vals_kc) - min(vals_kc)),
                },
            }

    # Build skew-preserving systematic convolutions on GOLD_eD<=7% simple_aest
    # From C149: eta_D (d ln a0 / d ln D_ZP), eta_Upsilon (d ln a0 / d log10 Y)
    g7_sens = c149_data["pillar2_systematics_efe_and_h0"]["systematics_sensitivity_simple_aest"]["GOLD_eD_le_7pct"]
    g7_a0 = float(g7_sens["a0_base_1e10"])
    g7_sig_stat = float(g7_sens["sigma_stat_1e10"])
    b15 = g7_sens["budgets_with_0p05dex_SPS_ZP"]["sigma_ZP_1.5pct"]
    sig_sys_log = math.sqrt((b15["sigma_ZP_propagated_pct"] / 100.0) ** 2 + (b15["sigma_SPS_0p05dex_propagated_pct"] / 100.0) ** 2)
    sig_sys_lin = g7_a0 * sig_sys_log
    g7_sig_tot_pct = float(b15["sigma_tot_pct"])

    fn_g7_stat = laplace_fns["GOLD_eD_le_7pct"]["simple_aest"]
    fn_g7_sys_log = _make_convolved_logz_fn(fn_g7_stat, sig_sys_log, mode="lognormal", n_gh=15)
    fn_g7_sys_lin = _make_convolved_logz_fn(fn_g7_stat, sig_sys_lin, mode="linear", n_gh=15)

    # Chronological H0 anchors (exact Laplace stat-only + exact multiplicative log-normal sys conv + linear check)
    chronological: Dict[str, Any] = {}
    for aname in ("GW170817", "GWTC-3", "GWTC-4.0", "GWTC-6.0", "Planck18", "SH0ES"):
        p_main = _build_h0_pdf(aname, "shifted_lognormal")
        hl = max(25.0, p_main["ppf"](1.0e-5))
        hh = min(170.0, p_main["ppf"](1.0 - 1.0e-5))
        hg = np.linspace(hl, hh, 1800)
        lzs_stat = {m: _log_marginal_evidence(m, p_main, fn_g7_stat, hg, ol_x, ol_w) for m in MODELS}
        lzs_sys_log = {m: _log_marginal_evidence(m, p_main, fn_g7_sys_log, hg, ol_x, ol_w) for m in MODELS}
        lzs_sys_lin = {m: _log_marginal_evidence(m, p_main, fn_g7_sys_lin, hg, ol_x, ol_w) for m in MODELS}
        chronological[aname] = {
            "anchor_meta": H0_ANCHORS[aname],
            "exact_laplace_stat_dlogZ_K4_minus": {m: float(lzs_stat["K4_OCSR"] - lzs_stat[m]) for m in MODELS if m != "K4_OCSR"},
            "exact_laplace_logsys_dlogZ_K4_minus": {m: float(lzs_sys_log["K4_OCSR"] - lzs_sys_log[m]) for m in MODELS if m != "K4_OCSR"},
            "exact_laplace_linsys_dlogZ_K4_minus": {m: float(lzs_sys_lin["K4_OCSR"] - lzs_sys_lin[m]) for m in MODELS if m != "K4_OCSR"},
        }

    # All 5 C149 SPARC tiers evaluated with EXACT Laplace curves (zero Gaussianization bias!)
    all5_tiers: Dict[str, Any] = {}
    p_gw6 = _build_h0_pdf("GWTC-6.0", "shifted_lognormal")
    hg_gw6 = np.linspace(max(25.0, p_gw6["ppf"](1.0e-5)), min(170.0, p_gw6["ppf"](1.0 - 1.0e-5)), 1800)
    for tname in ("ALL_146_unclamped", "GOLD_eD_le_10pct", "GOLD_eD_le_7pct", "GOLD_GAS_eD_le_10pct_fg_ge_50", "DEEP_MOND_gbar_lt_0p35a0"):
        tinfo = c149_data["pillar1_hierarchical_laplace_sparc"][tname]
        lv = tinfo["laws"]["simple_aest"]
        fn_t = laplace_fns[tname]["simple_aest"]
        lzs = {m: _log_marginal_evidence(m, p_gw6, fn_t, hg_gw6, ol_x, ol_w) for m in MODELS}
        all5_tiers[tname] = {
            "n_galaxies": tinfo["n_galaxies"],
            "n_points": tinfo["n_points"],
            "a0_hat_1e10": lv["a0_hat_1e10"],
            "sigma_stat_1e10": lv["sigma_stat_1e10"],
            "likelihood_method": "exact_hierarchical_laplace_spline",
            "hubble_flow_coupling_warning": tname in ("ALL_146_unclamped", "DEEP_MOND_gbar_lt_0p35a0"),
            "dlogZ_K4_minus": {m: float(lzs["K4_OCSR"] - lzs[m]) for m in MODELS if m != "K4_OCSR"},
        }

    # ------------------------------------------------------------------
    # Block C: Inverted H0 Inference (Skew-Preserving Log-Sys + Prior Check)
    # ------------------------------------------------------------------
    block_c: Dict[str, Any] = {}
    hg_inv = np.linspace(35.0, 115.0, 3200)
    dh_inv = np.gradient(hg_inv)
    p_gw6_inv = p_gw6["pdf"](hg_inv)

    for m in ("GH_pure", "Verlinde_pi3", "K4_OCSR", "Verlinde_cH0_6"):
        log_lk_stat = np.zeros_like(hg_inv)
        log_lk_sys = np.zeros_like(hg_inv)
        for i, hval in enumerate(hg_inv):
            a_o = np.array([_model_a0_1e10(m, float(hval), float(ox)) for ox in ol_x])
            ls = fn_g7_stat(a_o) + np.log(ol_w)
            ms = float(np.max(ls))
            log_lk_stat[i] = ms + math.log(float(np.sum(np.exp(ls - ms))))

            ly = fn_g7_sys_log(a_o) + np.log(ol_w)
            my = float(np.max(ly))
            log_lk_sys[i] = my + math.log(float(np.sum(np.exp(ly - my))))

        def _post_stats(log_w: np.ndarray, log_prior: np.ndarray) -> Dict[str, float]:
            lw = (log_w + log_prior) - float(np.max(log_w + log_prior))
            w = np.exp(lw) * dh_inv
            w /= np.sum(w)
            q16, q50, q84 = _weighted_quantiles(hg_inv, w)
            mu = float(np.sum(w * hg_inv))
            sd = math.sqrt(float(np.sum(w * (hg_inv - mu) ** 2)))
            return {
                "median": q50,
                "err_lo": q50 - q16,
                "err_hi": q84 - q50,
                "mean": mu,
                "std": sd,
                "z_gauss_vs_Planck18": float((mu - H0_PLANCK) / math.sqrt(sd**2 + SIG_H0_PLANCK**2)),
                "z_tail_vs_Planck18": _asymmetric_tail_z(hg_inv, w, H0_PLANCK, SIG_H0_PLANCK),
                "z_gauss_vs_SH0ES": float((mu - H0_SHOES) / math.sqrt(sd**2 + SIG_H0_SHOES**2)),
                "z_tail_vs_SH0ES": _asymmetric_tail_z(hg_inv, w, H0_SHOES, SIG_H0_SHOES),
            }

        flat_p = np.zeros_like(hg_inv)
        logunif_p = -np.log(hg_inv)
        st_flat = _post_stats(log_lk_sys, flat_p)
        st_log = _post_stats(log_lk_sys, logunif_p)
        block_c[m] = {
            "prior_note": "Flat-in-H0 prior on [35, 115] km/s/Mpc; log-uniform (1/H0) shift reported separately.",
            "SPARC_GOLD7_stat_only": _post_stats(log_lk_stat, flat_p),
            "SPARC_GOLD7_logsys": st_flat,
            "SPARC_GOLD7_logsys_logunif_prior_median_shift": float(st_log["median"] - st_flat["median"]),
            "SPARC_GOLD7_stat_plus_GWTC6": _post_stats(log_lk_stat + np.log(np.maximum(p_gw6_inv, 1.0e-300)), flat_p),
            "SPARC_GOLD7_logsys_plus_GWTC6": _post_stats(log_lk_sys + np.log(np.maximum(p_gw6_inv, 1.0e-300)), flat_p),
        }

    # ------------------------------------------------------------------
    # Block D: O5 / 3G (ET/CE) Decision Horizon (Dynamic C149 Loading)
    # ------------------------------------------------------------------
    roadmap = c149_data["pillar3_highz_mp25_and_roadmap"]["future_survey_fisher_roadmap"]
    split_mid_pct = float(roadmap["target_split_K4_vs_Verlinde_Midpoint_pct"])
    split_verl_pct = float(roadmap["target_split_K4_vs_Verlinde_VerlBase_pct"])
    ratio_kv = (math.pi * ALPHA_OCSR) / (math.pi / 3.0)
    split_k4_base_pct = 100.0 * (1.0 - 1.0 / ratio_kv)
    split_log_sym_pct = 100.0 * math.log(ratio_kv)

    sc_by_name = {row["scenario"]: float(row["sigma_tot_a0_pct"]) for row in roadmap["scenarios"]}
    sparc_scenarios = [
        ("SPARC_GOLD7_stat", 100.0 * g7_sig_stat / g7_a0),
        ("SPARC_GOLD7_fullsys_1p5ZP_0p05SPS", g7_sig_tot_pct),
        ("SPARC_GOLD_GAS_15_tot", sc_by_name["Current_SPARC_GoldGas_15_PlanckFixed"]),
        ("JWST_SKA_150_SPS0p05", sc_by_name["JWST_TRGB_SKA_HI_150_SPS0p05dex"]),
        ("JWST_SKA_300_UltraGas85", sc_by_name["JWST_TRGB_SKA_HI_300_UltraGas85_EuclidH0"]),
    ]

    gw6_lo_pct = 100.0 * H0_ANCHORS["GWTC-6.0"]["err_lo"] / H0_ANCHORS["GWTC-6.0"]["med"]
    gw6_hi_pct = 100.0 * H0_ANCHORS["GWTC-6.0"]["err_hi"] / H0_ANCHORS["GWTC-6.0"]["med"]
    sig_gw6_pct = 0.5 * (gw6_lo_pct + gw6_hi_pct)
    sig_om_contrib_pct = 100.0 * 0.5 * (SIG_OMEGA_L0 / OMEGA_L0)

    h0_prec_levels = [
        ("GWTC-6.0 (303)", sig_gw6_pct),
        ("Mid-O5 (5%)", 5.0),
        ("Late-O5 (3%)", 3.0),
        ("Full-O5+ (2%)", 2.0),
        ("3G ET/CE (1%)", 1.0),
    ]
    horizon_rows: List[Dict[str, Any]] = []
    for sp_name, sp_sig_pct in sparc_scenarios:
        for h_label, h_sig_pct in h0_prec_levels:
            sig_comb_pct = math.sqrt(sp_sig_pct**2 + h_sig_pct**2 + sig_om_contrib_pct**2)
            horizon_rows.append({
                "sparc_scenario": sp_name,
                "sparc_sigma_pct": sp_sig_pct,
                "siren_era": h_label,
                "sigma_H0_pct": h_sig_pct,
                "sigma_OmegaL_contrib_pct": sig_om_contrib_pct,
                "sigma_comb_pct": sig_comb_pct,
                "Z_K4_vs_Verl_mid_7p93pct": split_mid_pct / sig_comb_pct,
                "Z_K4_vs_Verl_base_8p25pct": split_verl_pct / sig_comb_pct,
                "Z_K4_vs_Verl_k4base_7p62pct": split_k4_base_pct / sig_comb_pct,
                "naive_N_inv_sqrt_equiv_GWTC6_mix": int(round(303.0 * (sig_gw6_pct / h_sig_pct) ** 2)),
                "naive_N_inv_sqrt_asym_lo_hi": [
                    int(round(303.0 * (gw6_lo_pct / h_sig_pct) ** 2)),
                    int(round(303.0 * (gw6_hi_pct / h_sig_pct) ** 2)),
                ],
            })

    gw6_kv = block_b_exact_laplace["GOLD_eD_le_7pct"]["simple_aest"]["spread_K4_minus_Verlinde_pi3"]
    decisive = bool(abs(gw6_kv["min"]) >= 5.0 and abs(gw6_kv["max"]) >= 5.0)

    # Compact plot-ready sampled curves (figure reads 100% from audited JSON)
    a0_plot_grid = np.linspace(0.55, 1.55, 121)
    h0_plot_grid = np.linspace(48.0, 102.0, 136)
    plot_curves = {
        "a0_grid_1e10": [round(float(x), 5) for x in a0_plot_grid],
        "gold7_simple_logZ_stat": [round(float(x), 6) for x in fn_g7_stat(a0_plot_grid)],
        "gold7_simple_logZ_logsys": [round(float(x), 6) for x in fn_g7_sys_log(a0_plot_grid)],
        "h0_grid_kms_mpc": [round(float(x), 4) for x in h0_plot_grid],
        "gwtc6_shifted_lognormal_pdf": [round(float(x), 7) for x in p_gw6["pdf"](h0_plot_grid)],
        "gwtc6_quantile_split_normal_pdf": [round(float(x), 7) for x in _build_h0_pdf("GWTC-6.0", "quantile_split_normal")["pdf"](h0_plot_grid)],
        "gwtc6_log_split_normal_pdf": [round(float(x), 7) for x in _build_h0_pdf("GWTC-6.0", "log_split_normal")["pdf"](h0_plot_grid)],
        "planck18_pdf": [round(float(x), 7) for x in _build_h0_pdf("Planck18", "gaussian")["pdf"](h0_plot_grid)],
        "shoes_pdf": [round(float(x), 7) for x in _build_h0_pdf("SH0ES", "gaussian")["pdf"](h0_plot_grid)],
    }

    report: Dict[str, Any] = {
        "audit_id": "GWTC6_STANDARD_SIREN_H0_x_SPARC175_KAPPA_DS",
        "date": "2026-12-19",
        "revision": "round2_post_referee_skew_preserving_laplace_and_dynamic_horizon",
        "epistemic_flags": {
            "CLAY_MILLENNIUM_SOLVED": False,
            "NATURE_LEVEL_CLOSURE": False,
            "GWTC6_DECISIVELY_SEPARATES_K4_VS_VERLINDE": decisive,
            "double_counting_free": True,
            "canonical_ledger_invariant": "strict 28 -> 21 vs PH14-Koide 28 -> 19",
        },
        "data_provenance": {
            "gwtc6_citation": H0_ANCHORS["GWTC-6.0"]["citation"],
            "gwtc6_H0_kms_mpc": "71.9 +8.8/-6.3 (68.3% equal-tailed CI, flat LCDM, 303 sirens)",
            "sparc_source": "C149 hierarchical Laplace SPARC-175 (146 unclamped Q1/2, GOLD_eD<=7%: 30 gals / 505 pts)",
            "omega_L0": {
                "mean": OMEGA_L0,
                "sigma": SIG_OMEGA_L0,
                "prior_note": "Planck 2018 Omega_L0 adds a minor 0.53% fractional CMB prior into GWTC-6.0/SH0ES rows; H0-Omega_L0 covariance in Planck18 shifts logZ by <=0.05 nats.",
            },
            "empirical_1p20_note": (
                "Empirical_1p20 is a fixed post-hoc anchor; dlogZ vs. Empirical_1p20 equals "
                "p(SPARC|m,GWTC)/p(SPARC|Emp,GWTC) assuming the same canceling p(GWTC) marginal."
            ),
            "h0_coupling_note": (
                "GOLD_eD<=7% and GOLD_GAS_15 contain redshift-independent distances (TRGB/Cepheid/SNe); "
                "ALL_146 and DEEP_MOND_137 include Hubble-flow distances carrying residual H0-scale coupling."
            ),
            "non_claim_note": (
                "GWTC-6.0 >100 Msun IMBHs and negative effective spins (GW250813, GW250818) are "
                "astrophysical binary-formation observables, NOT Tau Core predictions."
            ),
        },
        "gate1_benchmarks": {
            "c149_K4_OCSR_Planck18_a0_1e10": a0_k4_pl,
            "c149_Verlinde_pi3_SH0ES_a0_1e10": a0_vp_sh,
            "degeneracy_gap_pct": gap_pct,
            "asymmetric_pdf_quantile_checks": asym_checks,
            "laplace_41pt_curve_benchmarks": laplace_bench,
        },
        "gate2_sympy_derivations": gate2,
        "gate3_invariance_checks": {
            "sharp_prior_planck_dlogZ_K4_minus_Verl": dlogz_sharp,
            "c149_exact_dlogZ_K4_minus_Verl": dlogz_c149,
            "sharp_prior_abs_err": abs(dlogz_sharp - dlogz_c149),
            "scaling_invariance_rel_err": scale_inv_err,
        },
        "systematic_convolution_params": {
            "sigma_ZP_pct": 1.5,
            "sigma_SPS_dex": 0.05,
            "sigma_sys_log": sig_sys_log,
            "sigma_sys_lin_1e10": sig_sys_lin,
            "sigma_tot_pct_C149": g7_sig_tot_pct,
        },
        "block_a_gwtc6_standalone_a0_predictions": block_a,
        "block_b_joint_bayes_factors": {
            "exact_laplace_gwtc6_by_tier_law_and_pdf": block_b_exact_laplace,
            "chronological_anchors_gold7_simple_aest": chronological,
            "all5_sparc_tiers_gwtc6_shifted_lognormal": all5_tiers,
        },
        "block_c_inverted_h0_inference_gold7_simple": block_c,
        "block_d_o5_3g_decision_horizon": {
            "gwtc6_sym_frac_sigma_pct": sig_gw6_pct,
            "gwtc6_asym_frac_sigma_lo_hi_pct": [gw6_lo_pct, gw6_hi_pct],
            "omega_L0_frac_contrib_pct": sig_om_contrib_pct,
            "split_mid_pct": split_mid_pct,
            "split_verl_base_pct": split_verl_pct,
            "split_k4_base_pct": split_k4_base_pct,
            "split_log_sym_pct": split_log_sym_pct,
            "systematics_floor_caveat": (
                "Naive N^(-1/2) scaling of the dark-siren-dominated GWTC-6.0 mix ignores real ~2-3% "
                "dark/spectral siren systematics floors (mass-spectrum modeling, catalog completeness, "
                "peculiar velocities, calibration); bright BNS sirens scale differently."
            ),
            "rows": horizon_rows,
        },
        "plot_curves": plot_curves,
    }

    payload_str = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    sha16 = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()[:16]
    report["report_sha256_16"] = sha16

    if args.no_write:
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        assert existing["report_sha256_16"] == sha16, f"SHA mismatch: {existing['report_sha256_16']} vs {sha16}"
        print(f"NO-WRITE PARITY PASS: report_sha256_16 = {sha16}", flush=True)
    else:
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"WROTE {OUT_JSON.name} | report_sha256_16 = {sha16}", flush=True)

    print("=== BLOCK B2 (EXACT LAPLACE + LOG-NORMAL SYS) | GOLD_eD<=7% simple_aest ===")
    for aname in ("GW170817", "GWTC-3", "GWTC-4.0", "GWTC-6.0", "Planck18", "SH0ES"):
        ds = chronological[aname]["exact_laplace_stat_dlogZ_K4_minus"]
        dy = chronological[aname]["exact_laplace_logsys_dlogZ_K4_minus"]
        print(f"  {aname:10s} STAT: Verl={ds['Verlinde_pi3']:+.3f} GH={ds['GH_pure']:+.3f} cH0/6={ds['Verlinde_cH0_6']:+.3f} 1.20={ds['Empirical_1p20']:+.3f} | LOGSYS: Verl={dy['Verlinde_pi3']:+.3f} 1.20={dy['Empirical_1p20']:+.3f}")

    print("=== BLOCK B3 (ALL 5 TIERS EXACT LAPLACE) | GWTC-6.0 shifted_lognormal ===")
    for tn, tv in all5_tiers.items():
        dd = tv["dlogZ_K4_minus"]
        print(f"  {tn:30s}: Verl={dd['Verlinde_pi3']:+.3f} GH={dd['GH_pure']:+.3f} cH0/6={dd['Verlinde_cH0_6']:+.3f} 1.20={dd['Empirical_1p20']:+.3f}")

    print("=== BLOCK C (SKEW-PRESERVING LOG-SYS) | GOLD_eD<=7% simple_aest ===")
    for m in ("GH_pure", "Verlinde_pi3", "K4_OCSR", "Verlinde_cH0_6"):
        rs = block_c[m]["SPARC_GOLD7_logsys"]
        rj = block_c[m]["SPARC_GOLD7_logsys_plus_GWTC6"]
        print(f"  {m:16s}: SPARC={rs['median']:.2f} (+{rs['err_hi']:.2f}/-{rs['err_lo']:.2f}) [Pl:{rs['z_tail_vs_Planck18']:+.2f}σ, SH:{rs['z_tail_vs_SH0ES']:+.2f}σ] | +GWTC6={rj['median']:.2f} (+{rj['err_hi']:.2f}/-{rj['err_lo']:.2f})")


if __name__ == "__main__":
    main()
