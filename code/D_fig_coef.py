"""工作 D:簡報第 10 頁用的 V0–V5 類型係數比較圖。

只讀 output/D_robustness/ 的 D1、D3、D4,不重新估計模型。
用法:  python code/D_fig_coef.py
輸出:  output/D_robustness/fig_coef_V0_V5.png
需要:  pandas, matplotlib(不需要 statsmodels)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent.parent / "output" / "D_robustness"
FONTS = ["PingFang TC", "Microsoft JhengHei", "Heiti TC", "Noto Sans CJK TC"]
installed = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in FONTS if f in installed][:1] + ["DejaVu Sans"],   # 後者補中文字型缺的 − 與 ≥
    "axes.unicode_minus": False,
})
SIG, NS, INK, INK2, GRID, BAND = "#257de0", "#767676", "#191919", "#666666", "#e6e6e6", "#f4f4f4"

YS = [("next_bb_morning", "隔天 body battery", "分，越高越好"),
      ("next_rhr", "隔天靜息心率", "次/分，越高越差"),
      ("next_stress_mean", "隔天平均壓力", "分，越高越差")]
TYPES = [("CYCLING", "騎乘"), ("INDOOR_CARDIO", "有氧"), ("RUNNING", "跑步"), ("STRENGTH_TRAINING", "肌力")]
VERS = [("V0", "V0 主分析"), ("V1", "V1 不含 c92e"), ("V2", "V2 不含騎乘"), ("V3", "V3 純單一類型日"),
        ("V4", "V4 個人固定效應"), ("V5", "V5 不含騎乘+個人")]


def read(name):
    d = pd.read_csv(OUT / name, encoding="utf-8-sig")
    d["v"] = d["版本"].str[:2]
    return d


coef, flag, samp = read("D3_全部係數_HC3.csv"), read("D4_類型係數標記.csv"), read("D1_樣本數.csv")
coef["類型"] = coef["變數"].str.extract(r"\[T\.([A-Z_]+)\]$")[0]
coef = coef.dropna(subset=["類型"]).set_index(["Y", "v", "類型"])

# 圖上註記的事實先用資料核對,不符就停止
fe = samp[samp["v"].isin(["V4", "V5"])]
assert ((fe["完整樣本n"] - fe["估計用n"]) == 2).all()
assert fe["移除的飽和列"].str.contains("7c2f").all() and fe["移除的飽和列"].str.contains("018b").all()
top = flag[(flag["類型"] == "CYCLING") & flag["v"].isin(["V0", "V4"])]
assert (top["樣本最多者"] == "b2ce").all() and (top["該類型n"] == 75).all()
assert ((top["樣本最多者占比"] * top["該類型n"]).round() == 70).all()
v3 = flag[(flag["類型"] == "CYCLING") & (flag["v"] == "V3")]
assert (v3["該類型n"] == 69).all() and ((v3["樣本最多者占比"] * 69).round() == 65).all()

fig, axes = plt.subplots(3, 4, figsize=(13.33, 7.5), sharex="row", sharey=True, facecolor="white")
fig.subplots_adjust(left=0.135, right=0.985, top=0.80, bottom=0.135, wspace=0.06, hspace=0.42)

for i, (y, yname, unit) in enumerate(YS):
    r = coef.loc[y]
    lo, hi = min(r["CI_low"].min(), 0), max(r["CI_high"].max(), 0)
    pad = (hi - lo) * 0.05
    for j, (t, tname) in enumerate(TYPES):
        ax = axes[i, j]
        ax.set_xlim(lo - pad, hi + pad + (6 if y == "next_bb_morning" else 0))   # 右側留給數值標籤
        ax.set_ylim(5.6, -0.6)
        ax.axhspan(3.5, 5.6, color=BAND, lw=0, zorder=0)
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=1)
        ax.axvline(0, color=INK, lw=1.2, zorder=2)
        for k, (v, _) in enumerate(VERS):
            if (y, v, t) not in coef.index:
                ax.text(0, k, "騎乘已剔除", ha="center", va="center", fontsize=9, color=INK2,
                        bbox=dict(fc=BAND if k > 3 else "white", ec="none", pad=1.5), zorder=3)
                continue
            c = coef.loc[(y, v, t)]
            sig = c["p_HC3"] < 0.05
            col = SIG if sig else NS
            ax.plot([c["CI_low"], c["CI_high"]], [k, k], color=col, lw=2, solid_capstyle="round", zorder=4)
            ax.plot(c["係數"], k, "o", ms=8, mfc=col if sig else "white", mec=col, mew=1.8, zorder=5)
            if y == "next_bb_morning" and t == "CYCLING" and v in ("V0", "V4"):
                txt = f"{c['係數']:.1f}".replace("-", "−")
                ax.text(c["CI_high"] + 1.2, k, txt, va="center", fontsize=12, weight="bold", color=INK)
        ax.set_yticks(range(6), [n for _, n in VERS])
        ax.tick_params(length=0, labelsize=10, colors=INK2)
        ax.tick_params(axis="y", labelcolor=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            head = "騎乘（70/75 筆來自 b2ce）" if t == "CYCLING" else tname
            ax.annotate(head, (0.5, 1), xytext=(0, 27), xycoords="axes fraction", textcoords="offset points",
                        ha="center", fontsize=13, weight="bold", color=INK)
    axes[i, 0].annotate(f"{yname}（{unit}）", (0, 1), xytext=(-118, 7), xycoords="axes fraction",
                        textcoords="offset points", fontsize=11.5, weight="bold", color=INK)

fig.text(0.015, 0.95, "控制個人後，body battery 的類型差異消失", fontsize=21, weight="bold", color=INK)
fig.text(0.015, 0.912, "各類型相對於步行的係數與 95% 信賴區間（M2，HC3）；黑色直線為 0，表示與步行無差異",
         fontsize=12, color=INK2)
fig.legend(handles=[
    Line2D([], [], color=SIG, marker="o", ms=8, lw=2, label="p < 0.05（未校正）"),
    Line2D([], [], color=NS, marker="o", ms=8, lw=2, mfc="white", mew=1.8, label="p ≥ 0.05"),
    plt.Rectangle((0, 0), 1, 1, fc="#e9e9e9", ec="none", label="加入個人固定效應")],
    loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=3, frameon=False, fontsize=11, labelcolor=INK)
fig.text(0.015, 0.022,
         "V4、V5 估計時排除 7c2f、018b 各 1 筆（每人只有一筆，無法作組內比較）。"
         "騎乘有 Y 值的 75 筆中，70 筆來自 b2ce（V3 為 65/69），騎乘係數難以推論到其他人。\n"
         "壓力的騎乘係數在 V1、V3 個別顯著，但類型整體檢定不顯著。"
         "V4 信賴區間仍寬，不顯著不代表沒有影響。",
         fontsize=10.5, color=INK2, linespacing=1.6, va="bottom")
fig.savefig(OUT / "fig_coef_V0_V5.png", dpi=200, facecolor="white")
print("已輸出", OUT / "fig_coef_V0_V5.png")
