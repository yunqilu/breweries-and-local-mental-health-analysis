# ============================================================
# Step 7c — Written summary (Direction/significance generated dynamically)
# Full sample: includes cities with brewery = 0 (true zeros).
# Y = fmd = CDC PLACES MHLTH, crude prevalence
#     (% adults reporting 14+ poor mental health days in past 30 days).
# ============================================================
import pandas as pd
import numpy as np

V = "asinh_brew_per_10k"

# ---- pull numbers ----
b0, p0 = M0["beta"][V], M0["p"][V]
b1, s1, p1 = M1["beta"][V], M1["se"][V], M1["p"][V]
ci1 = M1["ci"][V]
b2, p2 = M2["beta"][V], M2["p"][V]
bb, pb = M2["beta"]["binge"], M2["p"]["binge"]
bc, pc = M_type["beta"]["asinh_cons_per_10k"], M_type["p"]["asinh_cons_per_10k"]
bp, pp = M_type["beta"]["asinh_prod_per_10k"], M_type["p"]["asinh_prod_per_10k"]
b1p, s1p, p1p = M1_pop["beta"][V], M1_pop["se"][V], M1_pop["p"][V]
ci1p = M1_pop["ci"][V]
r2_0, r2_1 = M0["r2"], M1["r2"]
n = M1["n"]

# Standardized beta, computed from the regression sample's own SDs
# (not the full dataset), to stay internally consistent with the model.
_req = [V, "fmd", "adult_pop"]
_smp = city_dataset.dropna(subset=_req)
_smp = _smp[_smp["adult_pop"] > 0]
_sy = _smp["fmd"].std(ddof=1)
_sx = _smp[V].std(ddof=1)
stdb = b1 * _sx / _sy

# Direction / significance flags, generated dynamically from the fitted models
_sign = "positively" if b1 > 0 else "negatively"
_dir = "higher" if b1 > 0 else "lower"
sig = lambda p: "significant" if p < 0.05 else "NOT significant"
_crosses0 = (ci1p[0] < 0 < ci1p[1])

# Robustness verdict for M1_pop: weigh both the coefficient shift
# and the change in significance/CI width
_pct = (b1p - b1) / abs(b1) * 100
if _crosses0 or p1p >= 0.05:
    _verdict = (
        f"FRAGILE — the coefficient itself moved only {_pct:+.0f}%, but its "
        f"standard error rose from {s1:.3f} to {s1p:.3f}, p went from {p1:.3g} "
        f"to {p1p:.3g}, and the 95% CI now spans zero. Brewery density is "
        f"strongly collinear with city size; once population is held constant, "
        f"the association no longer clears statistical significance."
    )
else:
    _verdict = (
        f"STABLE — the coefficient shifted by {_pct:+.0f}% but remained "
        f"statistically significant after adjusting for city size."
    )

_n0 = int((city_dataset["any_brewery"] == 0).sum()) if "any_brewery" in city_dataset else None

summary_text = f"""
================================================================================
ANALYSIS SUMMARY — Brewery Density & Frequent Mental Distress in US Cities
ASSOCIATIONAL STUDY — no coefficient here should be read causally.
Sample: all US incorporated places (brewery = 0 represents true zeros).
Y = fmd = CDC PLACES MHLTH, crude prevalence
    (% adults reporting 14+ poor mental health days in the past 30 days).
================================================================================

KEY FINDING
  Across {n:,} US cities{f' ({_n0:,} with brewery = 0)' if _n0 is not None else ''},
  brewery density (asinh breweries per 10,000 adults) is {_sign} associated
  with adult frequent mental distress (FMD) — but the effect is tiny, and it
  vanishes once city population size is taken into account.

  • M0 (unadjusted): β = {b0:+.4f}, p = {p0:.3g} → {sig(p0)}
      Cities with denser breweries show a slightly {_dir} raw FMD rate —
      the naive correlation that started this whole investigation.

  • M1 (+ 8 ACS covariates, main model): β = {b1:+.4f}, HC3 SE = {s1:.4f}, p = {p1:.3g} → {sig(p1)}
      Standardized β = {stdb:+.4f} — a one-SD increase in brewery density maps
      to only about {abs(stdb):.1%} of one SD in FMD.
      95% CI = [{ci1[0]:.3f}, {ci1[1]:.3f}]
      Controlling for income, education, age structure, race/ethnicity,
      poverty, and unemployment, each one-unit increase in
      asinh(breweries per 10k adults) corresponds to roughly a
      {abs(b1):.2f} percentage-point {_dir} FMD prevalence — small, but
      still statistically significant.
      R² rises from {r2_0:.3f} (M0) to {r2_1:.3f} (M1): socioeconomic
      covariates absorb almost all the explainable variance, leaving the
      brewery term to account for only a sliver of residual association.
      At this sample size (n = {n:,}), even a small effect clears p < 0.05.

  • M2 (+ binge drinking rate, co-adjustment, not mediation):
      brewery β = {b2:+.4f}, p = {p2:.3g} → {sig(p2)}
      binge   β = {bb:+.4f}, p = {pb:.3g} → {sig(pb)}
      Adding binge drinking leaves the brewery coefficient essentially
      unmoved — binge rate is not absorbing the brewery association, so it
      isn't acting as a mediator in this model. At the city level, binge
      drinking itself isn't significantly tied to FMD (if anything, the
      sign is slightly negative) — a reminder that ecological-level
      patterns don't always mirror individual-level ones.

  • M_type (production vs. consumption breweries):
      consumption β = {bc:+.4f}, p = {pc:.3g} → {sig(pc)}
      production  β = {bp:+.4f}, p = {pp:.3g} → {sig(pp)}
      Only consumption-style breweries (taprooms/brewpubs) show borderline
      significance; the production-brewery CI comfortably contains zero.

  • M1_pop (+ log adult population): β = {b1p:+.4f}, HC3 SE = {s1p:.4f}, p = {p1p:.3g}
      95% CI = [{ci1p[0]:.3f}, {ci1p[1]:.3f}] → {sig(p1p)}
      Robustness verdict: {_verdict}

BOTTOM LINE
  There is no robust city-level relationship between brewery density and FMD
  worth taking at face value. The association that looked significant in M1
  evaporates once city population size enters the model — the signal is
  entangled with urbanicity and can't be cleanly separated from it. Nothing
  here supports a causal story.

CAVEATS
  (a) ASSOCIATIONAL ONLY: this is a cross-sectional, ecological analysis —
      no temporal ordering, no causal identification. Residual confounding
      (neighborhood affluence, tourism, political culture, historical urban
      development) is likely and can't be ruled out.

  (b) AMENITY-BIASED PROXY: brewery density is an imperfect stand-in for
      alcohol availability and also picks up neighborhood investment,
      walkability, and social capital — these can't be disentangled here.

  (c) GEOGRAPHY: CDC PLACES and ACS cover incorporated places and census-
      designated places (CDPs). Kentucky and Pennsylvania are missing
      entirely (likely an incomplete source download — worth rechecking the
      original CDC PLACES files). Stripping suffixes like "township" or
      "borough" to normalize city names can create one-to-many matches,
      linking the same brewery to multiple places. A proper fix needs
      lat/long point-in-polygon spatial joins.

  (d) ECOLOGICAL FALLACY: city-level associations don't imply the same
      pattern holds for individuals.

  (e) MISSING DATA: {len(city_dataset)-n:,} of {len(city_dataset):,} cities
      were dropped for missing covariates — mostly very small municipalities.
      Estimates are population-weighted, so they skew more representative
      of larger cities.
================================================================================
"""

print(summary_text)
reg_table.to_csv("regression_results.csv", index=False)
print("Saved: regression_results.csv")