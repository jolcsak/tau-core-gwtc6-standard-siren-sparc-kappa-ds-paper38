# Tau Core Paper 38 — GWTC-6.0 Standard Sirens × SPARC-175 `κ_dS`

**Title (EN):** *Testing the Cosmological Acceleration Scale with LIGO–Virgo–KAGRA GWTC-6.0 Standard Sirens and SPARC-175 GOLD Galaxies: An Exact Skew-Preserving Bayesian Comparison of Tau Core `K4_OCSR` and Verlinde `π/3`*

**Cím (HU):** *A kozmológiai gyorsulási skála tesztelése a LIGO–Virgo–KAGRA GWTC-6.0 standard szirénáival és a SPARC-175 GOLD galaxisokkal: a Tau Core `K4_OCSR` és a Verlinde `π/3` pontos, ferdeség-megőrző Bayes-összehasonlítása*

**Author:** József Olcsák (`ORCID: 0009-0003-7311-6522`, `jolcsak@gmail.com`)  
**Version:** `v1.0.0` (`2026-12-20`, published on Zenodo & GitHub)  
**Zenodo Record DOI:** [`10.5281/zenodo.25439051`](https://doi.org/10.5281/zenodo.25439051) (`https://zenodo.org/records/25439051`)  
**Zenodo Concept DOI:** [`10.5281/zenodo.25439050`](https://doi.org/10.5281/zenodo.25439050)  
**GitHub Repository:** [`jolcsak/tau-core-gwtc6-standard-siren-sparc-kappa-ds-paper38`](https://github.com/jolcsak/tau-core-gwtc6-standard-siren-sparc-kappa-ds-paper38)  
**Audit provenance:** Round-2 hostile Gate-4 Stage-A `PASS` (`0/0/0`) & Stage-B `PASS` (`0/0/2`), `report_sha256_16 = 4ef0296398bf6754`

## Key Result & Epistemic Boundaries

Combining the December 2026 LVK **`GWTC-6.0`** standard-siren constraint (`arXiv:2612.23218`, `303` sirens, $H_0 = 71.9^{+8.8}_{-6.3}\;\mathrm{km\,s^{-1}\,Mpc^{-1}}$, `68.3%` equal-tailed CI) with exact hierarchical Laplace likelihoods from the **`SPARC-175 GOLD_eD≤7%`** sample (`30` galaxies, `505` points, `C149`):

- **`K4_OCSR` vs. `Verlinde π/3`:** statistically **inconclusive** ($\Delta\ln Z = -0.076$ stat-only / $-0.086$ log-normal sys.; 3-PDF spread `0.036` nats).
- **`K4_OCSR` vs. `Verlinde cH₀/6`:** weakly favored ($\Delta\ln Z = +1.286$ stat-only / $+1.083$ log-normal sys.).
- **`K4_OCSR` vs. fixed empirical $a_0 = 1.20\times 10^{-10}\;\mathrm{m\,s^{-2}}$:** strongly favored stat-only ($+8.237$ nats) and moderately favored after multiplicative log-normal systematic convolution ($+4.699$ nats, Trotta 2008 revised Jeffreys scale).
- **Decision horizon (`3σ` separation of the `7.93%` split):** requires **both** `JWST+SKA 300 UltraGas85` (`2.31%` $a_0$ precision) and $\sigma(H_0)/H_0 \le 1\%$ bright-siren precision (`3G ET/CE`, $Z = 3.08\sigma$).

Strict flags: `GWTC6_DECISIVELY_SEPARATES_K4_VS_VERLINDE = false`, `NATURE_LEVEL_CLOSURE = false`, `CLAY_MILLENNIUM_SOLVED = false`.  
`GWTC-6.0` $>100\,M_\odot$ IMBHs and negative effective spins (`GW250813`, `GW250818`) are astrophysical binary-formation observables and are explicitly **not** claimed as Tau Core predictions.

## Repository Contents

- `Tau_Core_Paper_38_GWTC6_Standard_Siren_H0_SPARC_Kappa_dS_EN.{tex,pdf}` — English manuscript
- `Tau_Core_Paper_38_GWTC6_Standard_Siren_H0_SPARC_Kappa_dS_HU.{tex,pdf}` — Hungarian manuscript
- `data/gwtc6_standard_siren_h0_sparc_kappa_ds_audit.json` — Deterministic audited JSON (`4ef0296398bf6754`)
- `scripts/verify_gwtc6_standard_siren_h0_sparc_kappa_ds_4gate.py` — 4-gate verification script (`--no-write` bit-exact SHA-256 parity)
- `scripts/make_fig_gwtc6_sparc_kappa_ds_bilingual.py` — 300-dpi bilingual figure generator
- `figures/fig1_gwtc6_standard_siren_h0_vs_sparc_kappa_ds_{en,hu}.{pdf,png}` — Publication figures

## Reproduction

```bash
python3 -W error scripts/verify_gwtc6_standard_siren_h0_sparc_kappa_ds_4gate.py --no-write
python3 -W error scripts/make_fig_gwtc6_sparc_kappa_ds_bilingual.py
pdflatex -interaction=nonstopmode Tau_Core_Paper_38_GWTC6_Standard_Siren_H0_SPARC_Kappa_dS_EN.tex
pdflatex -interaction=nonstopmode Tau_Core_Paper_38_GWTC6_Standard_Siren_H0_SPARC_Kappa_dS_HU.tex
```
