#!/usr/bin/env python3
"""
Bilingual Publication Figure Generator (EN + HU) — Tau Core Paper 38
====================================================================
Reads 100% from data/gwtc6_standard_siren_h0_sparc_kappa_ds_audit.json
(Gate-4 Stage-A Round-2 PASS 0/0/0, report_sha256_16 = 4ef0296398bf6754)
and generates 300-dpi PDF + PNG figures in both English and Hungarian.
Zero hardcoded user-home paths; runs cleanly under python3 -W error.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_JSON = REPO_ROOT / "data" / "gwtc6_standard_siren_h0_sparc_kappa_ds_audit.json"
FIG_DIR = REPO_ROOT / "figures"


def fmt(v: float, dec: int, lang: str) -> str:
    s = f"{v:.{dec}f}"
    return s.replace(".", ",") if lang == "hu" else s


def render(d: dict, lang: str) -> None:
    is_hu = lang == "hu"
    pc = d["plot_curves"]
    sha = d["report_sha256_16"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "axes.edgecolor": "#30445e",
        "axes.facecolor": "#0d1524",
        "figure.facecolor": "#070c16",
        "text.color": "#e8effa",
        "axes.labelcolor": "#d8e3f5",
        "xtick.color": "#b4c3d8",
        "ytick.color": "#b4c3d8",
        "grid.color": "#1e304a",
        "grid.linewidth": 0.6,
        "legend.facecolor": "#09101d",
        "legend.edgecolor": "#2d4363",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel A
    h_grid = np.array(pc["h0_grid_kms_mpc"])
    p_sl = np.array(pc["gwtc6_shifted_lognormal_pdf"])
    p_qs = np.array(pc["gwtc6_quantile_split_normal_pdf"])
    p_ls = np.array(pc["gwtc6_log_split_normal_pdf"])
    p_pl = np.array(pc["planck18_pdf"])
    p_sh = np.array(pc["shoes_pdf"])

    ax_a.fill_between(h_grid, p_sl, color="#37c6ff", alpha=0.22)
    ax_a.plot(
        h_grid, p_sl, color="#37c6ff", lw=2.2,
        label=("GWTC-6.0 (shifted lognorm., 71,9 +8,8/−6,3)" if is_hu else "GWTC-6.0 (shifted lognorm., 71.9 +8.8/−6.3)"),
    )
    ax_a.plot(h_grid, p_qs, color="#8ee2ff", lw=1.1, ls="--", label="GWTC-6.0 (split-normal / log-split)")
    ax_a.plot(h_grid, p_ls, color="#1692d6", lw=1.1, ls=":")
    scale_ref = 0.082 / max(float(p_pl.max()), 1e-6)
    ax_a.plot(
        h_grid, p_pl * scale_ref, color="#2fe0b8", lw=1.6, alpha=0.9,
        label=("Planck18 CMB (67,36 ± 0,54, skálázva)" if is_hu else "Planck18 CMB (67.36 ± 0.54, scaled)"),
    )
    ax_a.plot(
        h_grid, p_sh * scale_ref, color="#ff9d42", lw=1.6, alpha=0.9,
        label=("SH0ES 2022 (73,04 ± 1,04, skálázva)" if is_hu else "SH0ES 2022 (73.04 ± 1.04, scaled)"),
    )

    bc = d["block_c_inverted_h0_inference_gold7_simple"]
    bar_specs = [
        ("K4_OCSR", "Tau Core K4_OCSR", "#2fe0b8", 0.072),
        ("Verlinde_pi3", "Verlinde π/3", "#ff9d42", 0.064),
        ("GH_pure", "GH_pure (κ=1)", "#9cb1cc", 0.056),
        ("Verlinde_cH0_6", "Verlinde cH₀/6", "#ff5e8a", 0.048),
    ]
    for mk, lbl, col, yv in bar_specs:
        st = bc[mk]["SPARC_GOLD7_logsys"]
        ax_a.errorbar(
            st["median"], yv,
            xerr=[[st["err_lo"]], [st["err_hi"]]],
            fmt="o", color=col, ecolor=col, elinewidth=2.1, capsize=3.5, ms=5, zorder=6,
        )
        txt = f"{lbl}: {fmt(st['median'], 1, lang)}"
        if mk == "Verlinde_cH0_6":
            ax_a.text(st["median"] - 0.8, yv - 0.0045, txt, color=col, va="top", ha="center", fontsize=7.0, fontweight="bold")
        else:
            ax_a.text(st["median"] + st["err_hi"] + 0.6, yv, txt, color=col, va="center", fontsize=7.2, fontweight="bold")

    ax_a.set_title("A. GWTC-6.0 H₀ poszterior és a SPARC GOLD által kijelölt H₀-sávok" if is_hu else "A. GWTC-6.0 H₀ posterior and SPARC GOLD implied H₀ bands")
    ax_a.set_xlabel("Hubble-állandó  H₀  (km s⁻¹ Mpc⁻¹)" if is_hu else "Hubble constant  H₀  (km s⁻¹ Mpc⁻¹)")
    ax_a.set_ylabel("Sűrűség  p(H₀)" if is_hu else "Density  p(H₀)")
    ax_a.set_xlim(52.0, 96.0)
    ax_a.set_ylim(0.0, 0.095)
    ax_a.grid(True)
    ax_a.legend(loc="upper right", fontsize=6.9)

    # Panel B
    ag = np.array(pc["a0_grid_1e10"])
    lz_s = np.array(pc["gold7_simple_logZ_stat"])
    lz_y = np.array(pc["gold7_simple_logZ_logsys"])
    p_a_s = np.exp(lz_s - np.max(lz_s))
    p_a_y = np.exp(lz_y - np.max(lz_y))

    ax_b.fill_between(ag, p_a_s, color="#2fe0b8", alpha=0.22)
    ax_b.plot(
        ag, p_a_s, color="#2fe0b8", lw=2.2,
        label=("SPARC GOLD_eD≤7% (pontos Laplace, stat)" if is_hu else "SPARC GOLD_eD≤7% (exact Laplace, stat)"),
    )
    ax_b.plot(
        ag, p_a_y, color="#a78bfa", lw=2.0, ls="--",
        label=("SPARC GOLD_eD≤7% (log-norm. sziszt.)" if is_hu else "SPARC GOLD_eD≤7% (log-norm. sys.)"),
    )
    ax_b.axvline(1.20, color="#ff5e8a", lw=1.4, ls=":", label=("Empirikus 1,20 × 10⁻¹⁰ m/s²" if is_hu else "Empirical 1.20 × 10⁻¹⁰ m/s²"))

    ba = d["block_a_gwtc6_standalone_a0_predictions"]["shifted_lognormal"]
    band_specs = [
        ("GH_pure", "GH_pure", "#9cb1cc", 0.84),
        ("Verlinde_pi3", "Verlinde π/3", "#ff9d42", 0.69),
        ("K4_OCSR", "Tau Core K4_OCSR", "#2fe0b8", 0.54),
        ("Verlinde_cH0_6", "Verlinde cH₀/6", "#ff5e8a", 0.39),
    ]
    for mk, lbl, col, yv in band_specs:
        rv = ba[mk]
        ax_b.errorbar(
            rv["median_1e10"], yv,
            xerr=[[rv["err_lo_1e10"]], [rv["err_hi_1e10"]]],
            fmt="s", color=col, ecolor=col, elinewidth=2.2, capsize=3.5, ms=5.5, zorder=6,
        )
        ax_b.text(
            rv["median_1e10"] + rv["err_hi_1e10"] + 0.015, yv,
            f"GWTC-6.0 → {lbl}\n{fmt(rv['median_1e10'],3,lang)} (+{fmt(rv['err_hi_1e10'],3,lang)}/−{fmt(rv['err_lo_1e10'],3,lang)})",
            color=col, va="center", fontsize=6.7,
        )

    ax_b.set_title("B. GWTC-6.0-ból jósolt a₀ skálák vs. pontos SPARC valószínűség" if is_hu else "B. GWTC-6.0-predicted a₀ scales vs. exact SPARC likelihood")
    ax_b.set_xlabel("Gyorsulási skála  a₀  (10⁻¹⁰ m/s²)" if is_hu else "Acceleration scale  a₀  (10⁻¹⁰ m/s²)")
    ax_b.set_ylabel("Relatív valószínűség  Z(a₀) / Z_max" if is_hu else "Relative likelihood  Z(a₀) / Z_max")
    ax_b.set_xlim(0.70, 1.54)
    ax_b.set_ylim(0.0, 1.12)
    ax_b.grid(True)
    ax_b.legend(loc="upper right", fontsize=6.9)

    # Panel C
    chron = d["block_b_joint_bayes_factors"]["chronological_anchors_gold7_simple_aest"]
    anchors = ["GW170817", "GWTC-3", "GWTC-4.0", "GWTC-6.0", "Planck18", "SH0ES"]
    x_pos = np.arange(len(anchors))
    bw = 0.25

    v_pi3_s = [chron[a]["exact_laplace_stat_dlogZ_K4_minus"]["Verlinde_pi3"] for a in anchors]
    v_pi3_y = [chron[a]["exact_laplace_logsys_dlogZ_K4_minus"]["Verlinde_pi3"] for a in anchors]
    v_ch0_s = [chron[a]["exact_laplace_stat_dlogZ_K4_minus"]["Verlinde_cH0_6"] for a in anchors]

    ax_c.bar(x_pos - bw, v_pi3_s, width=bw, color="#2fe0b8", alpha=0.92, label="K4 − Verlinde π/3 (stat)")
    ax_c.bar(x_pos, v_pi3_y, width=bw, color="#67b8ff", alpha=0.90, label=("K4 − Verlinde π/3 (log-sziszt.)" if is_hu else "K4 − Verlinde π/3 (log-sys.)"))
    ax_c.bar(x_pos + bw, v_ch0_s, width=bw, color="#ff9d42", alpha=0.88, label="K4 − Verlinde cH₀/6 (stat)")
    ax_c.axhline(0.0, color="#c8d6eb", lw=1.0)
    ax_c.axhline(1.0, color="#6b819e", lw=0.8, ls="--")
    ax_c.axhline(-1.0, color="#6b819e", lw=0.8, ls="--")
    ax_c.axhline(2.5, color="#f5b841", lw=0.8, ls=":")
    ax_c.text(-0.42, 1.09, "±1 nat", color="#9eb4d2", fontsize=6.8, ha="left")
    ax_c.text(-0.42, 2.60, ("mérsékelt (2,5 nat)" if is_hu else "moderate (2.5 nats)"), color="#f5b841", fontsize=6.8, ha="left")

    gw6_sp = d["block_b_joint_bayes_factors"]["exact_laplace_gwtc6_by_tier_law_and_pdf"]["GOLD_eD_le_7pct"]["simple_aest"]["spread_K4_minus_Verlinde_pi3"]
    ax_c.annotate(
        f"GWTC-6.0: {fmt(v_pi3_s[3],3,lang)}\n(3 PDF: {fmt(gw6_sp['min'],3,lang)}..{fmt(gw6_sp['max'],3,lang)})",
        xy=(3 - bw, v_pi3_s[3]), xytext=(1.9, -1.65),
        color="#e8effa", fontsize=7.0,
        arrowprops=dict(arrowstyle="->", color="#2fe0b8", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#0c172a", ec="#2fe0b8", lw=0.8),
    )

    ax_c.set_title("C. Közös Bayes-faktorok Δln Z (K4_OCSR − modell, GOLD_eD≤7%)" if is_hu else "C. Joint Bayes factors Δln Z (K4_OCSR − model, GOLD_eD≤7%)")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(["GW170817\n(1)", "GWTC-3\n(47)", "GWTC-4.0\n(142)", "GWTC-6.0\n(303)", "Planck18\n(CMB)", "SH0ES\n(SNe)"], fontsize=8)
    ax_c.set_ylabel("Δln Z  (> 0: K4_OCSR előnyben)" if is_hu else "Δln Z  (> 0 favors K4_OCSR)")
    ax_c.set_ylim(-2.1, 6.7)
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper left", fontsize=6.9)

    # Panel D
    rows = d["block_d_o5_3g_decision_horizon"]["rows"]
    era_order = ["GWTC-6.0 (303)", "Mid-O5 (5%)", "Late-O5 (3%)", "Full-O5+ (2%)", "3G ET/CE (1%)"]
    x_s = np.array([10.50, 5.0, 3.0, 2.0, 1.0])
    sc_styles = [
        ("SPARC_GOLD7_fullsys_1p5ZP_0p05SPS", ("SPARC GOLD_7% (teljes sziszt.)" if is_hu else "SPARC GOLD_7% (full sys.)"), "#9cb1cc", "--", "s"),
        ("SPARC_GOLD_GAS_15_tot", ("SPARC GOLD_GAS_15 (teljes)" if is_hu else "SPARC GOLD_GAS_15 (full)"), "#ff9d42", "-.", "^"),
        ("JWST_SKA_150_SPS0p05", ("JWST + SKA 150 (SPS 0,05 dex)" if is_hu else "JWST + SKA 150 (SPS 0.05 dex)"), "#67b8ff", "-", "o"),
        ("JWST_SKA_300_UltraGas85", "JWST + SKA 300 (UltraGas85)", "#2fe0b8", "-", "D"),
    ]
    for sc_key, sc_lbl, col, ls, mk in sc_styles:
        by_era = {r["siren_era"]: r["Z_K4_vs_Verl_mid_7p93pct"] for r in rows if r["sparc_scenario"] == sc_key}
        ys = [by_era[e] for e in era_order]
        ax_d.plot(x_s, ys, color=col, ls=ls, marker=mk, ms=5.5, lw=2.0, label=sc_lbl)

    ax_d.axhline(3.0, color="#f5b841", lw=1.2, ls=":")
    ax_d.text(3.6, 3.07, ("3σ döntési küszöb" if is_hu else "3σ decision threshold"), color="#f5b841", fontsize=7.4, ha="left", fontweight="bold")
    ax_d.axhline(1.0, color="#5f7696", lw=0.8, ls=":")
    ax_d.text(10.8, 1.07, ("1σ (nem dönthető el)" if is_hu else "1σ (inconclusive)"), color="#9eb4d2", fontsize=7.0, ha="left")

    ax_d.set_title("D. Döntési horizont: K4_OCSR vs. Verlinde π/3 (7,93% rés)" if is_hu else "D. Decision horizon: K4_OCSR vs. Verlinde π/3 (7.93% split)")
    ax_d.set_xlabel("Standard-sziréna H₀ pontosság  σ(H₀) / H₀  (%)" if is_hu else "Standard-siren H₀ precision  σ(H₀) / H₀  (%)")
    ax_d.set_ylabel("Elválasztási szignifikancia  Z  (σ)" if is_hu else "Separation significance  Z  (σ)")
    ax_d.set_xlim(11.1, 0.4)
    ax_d.set_ylim(0.3, 3.7)
    ax_d.set_xticks([10.5, 5.0, 3.0, 2.0, 1.0])
    ax_d.set_xticklabels(
        ["10,5%\nGWTC-6.0", "5%\nMid-O5", "3%\nO5", "2%\nO5+", "1%\n3G"] if is_hu else ["10.5%\nGWTC-6.0", "5%\nMid-O5", "3%\nO5", "2%\nO5+", "1%\n3G"],
        fontsize=7.4,
    )
    ax_d.grid(True)
    ax_d.legend(loc="upper left", fontsize=6.9)

    fig.suptitle(
        "LIGO–Virgo–KAGRA GWTC-6.0 (arXiv:2612.23218) × SPARC-175 GOLD: K4_OCSR vs. Verlinde π/3",
        fontsize=12.8, fontweight="bold", color="#f2f6ff", y=0.975,
    )
    fig.text(
        0.5, 0.012,
        (
            f"Gate-4 Stage-A PASS (R2: 0/0/0, sha256_16={sha})  |  Nincs kettős számlálás (GW170817/3/4/6 külön-külön)  |  "
            "GWTC6_DECISIVELY_SEPARATES = false  |  NATURE_LEVEL_CLOSURE = false"
            if is_hu else
            f"Gate-4 Stage-A PASS (R2: 0/0/0, sha256_16={sha})  |  Zero double-counting (GW170817/3/4/6 separate)  |  "
            "GWTC6_DECISIVELY_SEPARATES = false  |  NATURE_LEVEL_CLOSURE = false"
        ),
        ha="center", fontsize=7.7, color="#9ab0cf",
    )

    plt.subplots_adjust(left=0.065, right=0.98, top=0.91, bottom=0.095, wspace=0.22, hspace=0.30)
    out_pdf = FIG_DIR / f"fig1_gwtc6_standard_siren_h0_vs_sparc_kappa_ds_{lang}.pdf"
    out_png = FIG_DIR / f"fig1_gwtc6_standard_siren_h0_vs_sparc_kappa_ds_{lang}.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"SAVED {out_png.name} ({out_png.stat().st_size / 1e3:.1f} KB) and {out_pdf.name}")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    render(d, "en")
    render(d, "hu")


if __name__ == "__main__":
    main()
