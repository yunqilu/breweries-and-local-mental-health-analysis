# ============================================================
# Step 7b — Forest plot: brewery β (+ binge) across models
# 取自上游 M0/M1/M2/M3/M_type/M1_pop，HC3 95% CI。
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

# (label, model, varname, 颜色组)  —— 从上到下画，故倒序排列
_rows = [
    ("M0  unadjusted",            M0,      "asinh_brew_per_10k", "brew"),
    ("M1  + ACS covariates",      M1,      "asinh_brew_per_10k", "brew"),
    ("M2  + binge",               M2,      "asinh_brew_per_10k", "brew"),
    ("M1_pop  + log(adult_pop)",  M1_pop,  "asinh_brew_per_10k", "brew"),
    ("M_type  consumption",       M_type,  "asinh_cons_per_10k", "brew"),
    ("M_type  production",        M_type,  "asinh_prod_per_10k", "brew"),
    ("M2  binge",                 M2,      "binge",              "binge"),
    ("M3  binge baseline",        M3,      "binge",              "binge"),
]

_data = []
for lbl, m, v, grp in _rows:
    b = m["beta"][v]; lo, hi = m["ci"][v]; p = m["p"][v]
    _data.append(dict(label=lbl, beta=b, lo=lo, hi=hi, p=p, grp=grp))

# y 位置：第一行画在最上面
_y = np.arange(len(_data))[::-1]

_C = {
    "brew_sig":  "#5BC8AF", "brew_ns":  "#5BC8AF",
    "binge_sig": "#E89B6C", "binge_ns": "#E89B6C",
}
def _color(d):
    base = d["grp"]
    return _C[f"{base}_sig"]

fig_forest, ax = plt.subplots(figsize=(11, 6.2))
fig_forest.patch.set_facecolor("#1D1D20")
ax.set_facecolor("#1D1D20")

# x=0 参考线
ax.axvline(0, color="#888890", lw=1.2, ls="-", zorder=1, alpha=0.9)

for d, yy in zip(_data, _y):
    c = _color(d)
    _ns = d["p"] >= 0.05          # 不显著 → 空心、虚线 CI
    # CI 横线
    ax.plot([d["lo"], d["hi"]], [yy, yy],
            color=c, lw=2.0, ls="--" if _ns else "-",
            alpha=0.55 if _ns else 0.95, zorder=2,
            solid_capstyle="round")
    # CI 端帽
    for xx in (d["lo"], d["hi"]):
        ax.plot([xx, xx], [yy-0.13, yy+0.13], color=c,
                lw=1.6, alpha=0.55 if _ns else 0.95, zorder=2)
    # 点估计：显著实心、不显著空心
    ax.scatter([d["beta"]], [yy], s=110, zorder=3,
               facecolor=("none" if _ns else c),
               edgecolor=c, linewidths=2.0)
    # 右侧标注 β 和 p
    _star = "" if _ns else ("***" if d["p"]<0.001 else "**" if d["p"]<0.01 else "*")
    ax.annotate(f"{d['beta']:+.3f}  (p={d['p']:.2g}){_star}",
                xy=(ax.get_xlim()[1], yy), xytext=(8, 0),
                textcoords="offset points", va="center", ha="left",
                color="#c8c8d0", fontsize=8.5,
                annotation_clip=False)

# 轴
ax.set_yticks(_y)
ax.set_yticklabels([d["label"] for d in _data], color="#e8e8ee", fontsize=9.5)
ax.set_xlabel("β  (percentage-point change in FMD;  HC3 95% CI)",
              color="#fbfbff", fontsize=10)
ax.set_title("Forest plot — brewery & binge coefficients across models",
             color="#fbfbff", fontsize=13, pad=12, loc="left")
ax.text(0, 1.02, "Weighted OLS (weights = adult_pop)  ·  filled = p<0.05, hollow = ns  ·  "
                 "ASSOCIATIONAL, not causal",
        transform=ax.transAxes, color="#909094", fontsize=8.5, va="bottom")

# 给右侧标注留白
_xl, _xr = ax.get_xlim()
ax.set_xlim(_xl, _xr + (_xr - _xl) * 0.32)

for sp in ax.spines.values():
    sp.set_edgecolor("#444448")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(colors="#909094", labelsize=9)
ax.grid(axis="x", color="#333336", lw=0.5, alpha=0.5)

# 分组分隔线（brewery 组 / binge 组之间）
_sep = _y[5] - 0.5   # production 行下方
ax.axhline(_sep, color="#444448", lw=0.7, ls=":", alpha=0.7)
ax.text(_xl, _y[0]+0.45, "BREWERY", color="#5BC8AF", fontsize=8,
        fontweight="bold", va="center", alpha=0.8)
ax.text(_xl, _y[6]+0.45, "BINGE", color="#E89B6C", fontsize=8,
        fontweight="bold", va="center", alpha=0.8)

plt.tight_layout()
plt.close("all")   # fig_forest 是 display 输出

print("Forest plot ready: fig_forest")
print(f"{'model':<26}{'β':>9}{'95% CI':>22}{'p':>10}{'sig':>5}")
for d in _data:
    print(f"{d['label']:<26}{d['beta']:>9.4f}"
          f"   [{d['lo']:>6.3f}, {d['hi']:>6.3f}]{d['p']:>10.3g}"
          f"{'  *' if d['p']<0.05 else '  ns':>5}")