
# ============================================================
# Step 6 — Hurdle decomposition  (full-sample, brewery=0 is a true zero)
#
#   Decomposes the brewery–FMD association into:
#     • Presence margin : any_brewery (0/1)
#     • Intensity margin: asinh_density_if_has (density among cities ≥1 brewery)
#
#   Left join in brewery_agg means zero-brewery cities are genuine zeros,
#   so this decomposition is now well-defined.
#   All models: weighted by adult_pop, HC3 robust SE.
#   ASSOCIATIONAL only — not causal.
# ============================================================
import numpy as np
import pandas as pd
import math

ACS_COVARS = [
    "med_hh_income", "pct_bachelors", "med_age",
    "poverty_rate", "unemp_rate",
    "pct_white", "pct_black", "pct_hispanic",
]
Y, W = "fmd", "adult_pop"

# ── 1.  Build hurdle variables ──────────────────────────────
_s = city_dataset.copy()
_s["any_brewery"]          = (_s["brewery_count"] > 0).astype(int)
_s["density_if_has"]       = _s["brewery_per_10k"] * _s["any_brewery"]
_s["asinh_density_if_has"] = np.arcsinh(_s["density_if_has"])

_req_base   = [Y, W] + ACS_COVARS
_req_m1     = _req_base + ["asinh_brew_per_10k"]
_req_hurdle = _req_base + ["any_brewery", "asinh_density_if_has"]

_s_m1     = _s.dropna(subset=_req_m1).copy();     _s_m1 = _s_m1[_s_m1[W] > 0]
_s_hurdle = _s.dropna(subset=_req_hurdle).copy();  _s_hurdle = _s_hurdle[_s_hurdle[W] > 0]

print(f"Hurdle sample (brewery + zero cities): {len(_s_hurdle):,}")
print(f"  Cities with ≥1 brewery: {_s_hurdle['any_brewery'].sum():,}  "
      f"({100*_s_hurdle['any_brewery'].mean():.1f}%)")
print(f"  Cities with 0 breweries: {(1-_s_hurdle['any_brewery']).sum():,}  "
      f"({100*(1-_s_hurdle['any_brewery'].mean()):.1f}%)")

# ── 2.  WLS + HC3 helper ────────────────────────────────────
def _fit(df, y, xcols, w):
    cols = [y] + list(xcols) + [w]
    d = df[cols].dropna().copy()
    n = len(d)
    Y_ = d[y].to_numpy(float)
    X  = np.column_stack([np.ones(n)] + [d[c].to_numpy(float) for c in xcols])
    nms = ["const"] + list(xcols)
    k  = X.shape[1]
    Wt = d[w].to_numpy(float)
    sw = np.sqrt(Wt)
    Xs, ys = X * sw[:, None], Y_ * sw
    XtXi = np.linalg.inv(Xs.T @ Xs)
    beta = XtXi @ (Xs.T @ ys)
    e    = Y_ - X @ beta
    h    = np.clip(np.einsum('ij,ij->i', X, (XtXi @ X.T).T) * Wt, 0.0, 0.9999)
    u    = sw * e / (1.0 - h)
    Xu   = Xs * u[:, None]
    V    = XtXi @ (Xu.T @ Xu) @ XtXi
    se   = np.sqrt(np.diag(V))
    t    = beta / se
    p    = np.array([float(math.erfc(abs(float(tv)) / math.sqrt(2))) for tv in t])
    ybar = np.average(Y_, weights=Wt)
    r2   = 1.0 - np.sum(Wt * e ** 2) / np.sum(Wt * (Y_ - ybar) ** 2)
    return dict(beta=dict(zip(nms, beta)), se=dict(zip(nms, se)),
                p=dict(zip(nms, p)), t=dict(zip(nms, t)),
                df_resid=n - k, n=n, r2=r2)

# ── 3.  Fit models ──────────────────────────────────────────
M1_h     = _fit(_s_m1,     Y, ["asinh_brew_per_10k"]             + ACS_COVARS, W)
M_hurdle = _fit(_s_hurdle, Y, ["any_brewery","asinh_density_if_has"] + ACS_COVARS, W)

# ── 4.  Standardised effects ────────────────────────────────
_std_y = max(_s_hurdle[Y].std(ddof=1), 1e-12)
_std   = {c: max(_s_hurdle[c].std(ddof=1), 1e-12)
          for c in ["any_brewery", "asinh_density_if_has", "asinh_brew_per_10k"] + ACS_COVARS}

def _std_b(res, v):
    return res["beta"][v] * _std.get(v, 1.0) / _std_y

def _part_r2(res, v):
    t2 = res["t"][v] ** 2
    return t2 / (t2 + res["df_resid"])

# ── 5.  Print results table ─────────────────────────────────
print("\n" + "=" * 92)
print("HURDLE DECOMPOSITION — presence vs intensity  [ASSOCIATIONAL]")
print("=" * 92)
print(f"{'Variable':<28}{'β':>9}{'HC3 SE':>9}{'p':>10}{'Std β':>9}{'Partial R²':>12}")
print("-" * 92)

for v in ["any_brewery", "asinh_density_if_has"]:
    b  = M_hurdle["beta"][v]
    se = M_hurdle["se"][v]
    p  = M_hurdle["p"][v]
    sb = _std_b(M_hurdle, v)
    pr = _part_r2(M_hurdle, v)
    print(f"  {v:<26}{b:>9.4f}{se:>9.4f}{p:>10.3g}{sb:>9.4f}{pr:>12.4f}")

print(f"\n  Reference — M1_h (asinh_brew_per_10k):")
_v = "asinh_brew_per_10k"
print(f"  {_v:<26}"
      f"{M1_h['beta'][_v]:>9.4f}"
      f"{M1_h['se'][_v]:>9.4f}"
      f"{M1_h['p'][_v]:>10.3g}"
      f"{_std_b(M1_h, _v):>9.4f}"
      f"{_part_r2(M1_h, _v):>12.4f}")

print(f"\nHurdle model R² = {M_hurdle['r2']:.4f}  N = {M_hurdle['n']:,}")
print(f"M1_h   ref  R² = {M1_h['r2']:.4f}    N = {M1_h['n']:,}")

# ── 6.  Interpret margins ───────────────────────────────────
_pa  = M_hurdle["p"]["any_brewery"]
_pi  = M_hurdle["p"]["asinh_density_if_has"]
_sig = lambda p: "significant (p<0.05)" if p < 0.05 else "NOT significant (p≥0.05)"

print(f"\nPresence  (any_brewery):        p = {_pa:.3g}  →  {_sig(_pa)}")
print(f"Intensity (asinh_density|has):  p = {_pi:.3g}  →  {_sig(_pi)}")

if   _pa < 0.05 and _pi >= 0.05:
    _interp = ("Signal sits at the PRESENCE margin: having ≥1 brewery is associated "
               "with FMD; additional density beyond that adds little.")
elif _pa >= 0.05 and _pi < 0.05:
    _interp = ("Signal sits at the INTENSITY margin: the presence of a brewery alone "
               "is not associated with FMD; density among brewery cities drives the link.")
elif _pa < 0.05 and _pi < 0.05:
    _interp = ("Both margins are independently significant: brewery presence AND "
               "density both associate with FMD after covariate adjustment.")
else:
    _interp = ("Neither margin is significant after full covariate adjustment — "
               "the M1 association is fragile and does not concentrate at a single "
               "threshold. Residual confounding is the most likely explanation.")

print(f"\n>> {_interp}")
print("\nNOTE: ASSOCIATIONAL only. This decomposition describes statistical margins,")
print("      not causal pathways. Do not interpret as evidence of a mechanism.")
