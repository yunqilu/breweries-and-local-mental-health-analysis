
# ============================================================
# Step 7a — Added-variable (partial regression) plot
#   x = residuals of asinh_brew_per_10k | ACS covariates (WLS)
#   y = residuals of fmd              | ACS covariates (WLS)
#   Slope of the scatter = M1 β exactly.
#
# Two overlaid trend lines:
#   • Weighted OLS  (= M1 β)
#   • Unweighted OLS  (shows how large cities steer the line)
#
# Bootstrap CI band (B=500) around weighted line.
# Colour = log(adult_pop); size ∝ √(adult_pop).
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── 0.  Reuse ACS_COVARS from regression_models block ──────
ACS_COVARS = [
    "med_hh_income", "pct_bachelors", "med_age",
    "poverty_rate", "unemp_rate",
    "pct_white", "pct_black", "pct_hispanic",
]
_BOOT_SEED = 42
_B         = 500          # bootstrap replicates

# ── 1.  Build plotting sample (same list-wise deletion as M1) ──
_req = ["fmd", "adult_pop", "asinh_brew_per_10k"] + ACS_COVARS
_pl  = city_dataset.dropna(subset=_req).copy()
_pl  = _pl[_pl["adult_pop"] > 0].reset_index(drop=True)
_n   = len(_pl)

print(f"Added-variable plot sample: {_n:,} cities")

# ── 2.  WLS residual helper (no import needed) ──────────────
def _wls_resid(df, y_col, x_cols, w_col):
    """Return WLS residuals of y_col on x_cols (with intercept)."""
    d  = df.copy()
    y  = d[y_col].to_numpy(float)
    X  = np.column_stack([np.ones(_n)] + [d[c].to_numpy(float) for c in x_cols])
    w  = d[w_col].to_numpy(float)
    sw = np.sqrt(w)
    b  = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return y - X @ b

_e_brew = _wls_resid(_pl, "asinh_brew_per_10k", ACS_COVARS, "adult_pop")
_e_fmd  = _wls_resid(_pl, "fmd",                ACS_COVARS, "adult_pop")
_w      = _pl["adult_pop"].to_numpy(float)
_log_pop = np.log(_w)

# ── 3.  Weighted & unweighted slope ────────────────────────
def _slope(x, y, w=None):
    if w is None:
        w = np.ones(len(x))
    sw = np.sqrt(w)
    xs, ys = x * sw, y * sw
    return float(np.sum(xs * ys) / np.sum(xs ** 2))

_beta_w  = _slope(_e_brew, _e_fmd, _w)
_beta_u  = _slope(_e_brew, _e_fmd)
_db_pct  = (_beta_u - _beta_w) / abs(_beta_w) * 100

print(f"Weighted  slope (= M1 β): {_beta_w:.4f}")
print(f"Unweighted slope:         {_beta_u:.4f}")
print(f"Δβ (unweighted − weighted) / |weighted|: {_db_pct:+.1f}%")

# ── 4.  Bootstrap CI for weighted slope ────────────────────
rng    = np.random.default_rng(_BOOT_SEED)
_boots = np.empty(_B)
for _i in range(_B):
    _idx = rng.integers(0, _n, size=_n)
    _boots[_i] = _slope(_e_brew[_idx], _e_fmd[_idx], _w[_idx])

_ci_lo, _ci_hi = np.percentile(_boots, [2.5, 97.5])
print(f"Bootstrap 95% CI (weighted): [{_ci_lo:.4f}, {_ci_hi:.4f}]  "
      f"{'crosses zero ✓' if _ci_lo < 0 < _ci_hi else 'does NOT cross zero'}")

# ── 5.  Trend line x-grid ──────────────────────────────────
_xmin, _xmax = _e_brew.min(), _e_brew.max()
_xgrid = np.linspace(_xmin, _xmax, 300)

# Bootstrap CI band: evaluate all bootstrap lines on grid
_boot_lines = np.empty((_B, 300))
rng2 = np.random.default_rng(_BOOT_SEED)
for _i in range(_B):
    _idx = rng2.integers(0, _n, size=_n)
    _s   = _slope(_e_brew[_idx], _e_fmd[_idx], _w[_idx])
    _boot_lines[_i] = _s * _xgrid
_band_lo = np.percentile(_boot_lines, 2.5,  axis=0)
_band_hi = np.percentile(_boot_lines, 97.5, axis=0)

# ── 6.  Colour scale: log(adult_pop) ───────────────────────
_cmap = plt.cm.viridis
_cnorm = mcolors.Normalize(vmin=_log_pop.min(), vmax=_log_pop.max())

# Point size ∝ √(adult_pop)
_sqrt_pop = np.sqrt(_w)
_sz = (_sqrt_pop / np.median(_sqrt_pop)) * 20
_sz = np.clip(_sz, 3, 200)

# ── 7.  Figure ─────────────────────────────────────────────
fig_avplot, ax = plt.subplots(figsize=(11, 7))
fig_avplot.patch.set_facecolor("#1D1D20")
ax.set_facecolor("#1D1D20")

# Scatter
_sc = ax.scatter(
    _e_brew, _e_fmd,
    c=_log_pop, cmap=_cmap, norm=_cnorm,
    s=_sz, alpha=0.55, linewidths=0.2,
    edgecolors="#ffffff20", zorder=2,
)

# Bootstrap CI band (weighted)
ax.fill_between(
    _xgrid, _band_lo, _band_hi,
    color="#ffd400", alpha=0.15, zorder=3,
    label="Bootstrap 95% CI (weighted)",
)

# Weighted trend line
ax.plot(
    _xgrid, _beta_w * _xgrid,
    color="#ffd400", lw=2.0, ls="-", zorder=4,
    label=f"Weighted OLS  β = {_beta_w:.3f}  (= M1 β)",
)

# Unweighted trend line
ax.plot(
    _xgrid, _beta_u * _xgrid,
    color="#FF9F9B", lw=1.6, ls="--", zorder=4,
    label=f"Unweighted OLS  β = {_beta_u:.3f}",
)

# Zero reference lines
ax.axhline(0, color="#555558", lw=0.7, ls=":", zorder=1)
ax.axvline(0, color="#555558", lw=0.7, ls=":", zorder=1)

# Axes labels
ax.set_xlabel(
    "asinh(breweries / 10k adults)  |  residualised on ACS covariates",
    color="#fbfbff", fontsize=11,
)
ax.set_ylabel(
    "Frequent mental distress (%)  |  residualised on ACS covariates",
    color="#fbfbff", fontsize=11,
)

# Title
ax.set_title(
    "Added-Variable Plot: brewery density → FMD  (after partialling out ACS covariates)\n"
    f"N = {_n:,}  ·  Weighted OLS = M1 β  ·  Δβ (weighted vs unweighted) = {_db_pct:+.1f}%",
    color="#fbfbff", fontsize=12, pad=12,
)

# Spines, ticks
for sp in ax.spines.values():
    sp.set_edgecolor("#444448")
ax.tick_params(colors="#909094", labelsize=9)

# Legend
ax.legend(
    loc="upper left", frameon=True, framealpha=0.25,
    facecolor="#1D1D20", edgecolor="#444448",
    labelcolor="#fbfbff", fontsize=9,
)

# Colorbar
_cb = fig_avplot.colorbar(_sc, ax=ax, pad=0.02, aspect=35, shrink=0.85)
_cb.set_label("log(adult population)", color="#fbfbff", fontsize=9)
plt.setp(_cb.ax.yaxis.get_ticklabels(), color="#909094", fontsize=8)

# Footer
fig_avplot.text(
    0.01, 0.005,
    "Bottom 5% cities by population excluded  |  Top 5% brewery density excluded  "
    "|  Point size ∝ √(adult pop)  |  Colour = log(adult pop)",
    color="#909094", fontsize=7.5, va="bottom",
)

plt.tight_layout()
plt.close("all")   # suppress auto-display; fig_avplot is the named display variable

print(f"\nFigure saved as fig_avplot  (single panel, {_n:,} cities)")
