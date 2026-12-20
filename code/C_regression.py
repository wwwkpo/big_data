"""工作 C:迴歸建模(步驟 3 簡單迴歸、步驟 4 多元迴歸、步驟 5 模型建立)。

研究問題:控制時長、強度等因素後,當天運動類型對隔天恢復還有獨立影響嗎?
資料:output/pairs.csv(A 產出,不另外清資料)

流程(三個主要 Y 各做一次;next_deep_pct 為輔助,不在此腳本):
  步驟 3  簡單迴歸:dur_min -> Y、avg_hr -> Y(斜率、p、R²、殘差圖)
  步驟 4  多元迴歸:Y ~ 類型(參照組 WALKING)+ 時長 + 平均心率 + 當天基準值
                      + 星期幾 + 隔天是否運動(HC3 穩健標準誤)
  步驟 5  模型建立:M0 到 M3 比較 Adj.R²、AIC、BIC;類型 × 時長交互作用 F 檢定;
          VIF;依 AIC 選最終模型並輸出診斷圖

用法(任何位置皆可):  python code/C_regression.py
輸出: output/C_regression/ 下的 CSV 表、PNG 圖、C_regression_summary.txt
需要: pandas, numpy, scipy, statsmodels, matplotlib
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "C_regression"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 設定(與 B 一致) ----------
MAIN_YS = {
    "next_rhr":         "隔天靜息心率(越高越差)",
    "next_bb_morning":  "隔天上午 body battery(越高越好)",
    "next_stress_mean": "隔天平均壓力(越高越差)",
}
# 當天基準值:pairs.csv 沒有 today_bb,body battery 以當天壓力代替(組內需確認)
BASELINE = {
    "next_rhr": "today_rhr",
    "next_bb_morning": "today_stress",
    "next_stress_mean": "today_stress",
}
T = 'C(etype, Treatment(reference="WALKING"))'   # 參照組:強度最低的步行

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "sans-serif"],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 200,
})

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


# ---------- 讀資料 ----------
df = pd.read_csv(ROOT / "output" / "pairs.csv", encoding="utf-8-sig")
df = df.rename(columns={"type": "etype"})
df["dur_c"] = df["dur_min"] - df["dur_min"].mean()   # 時長置中,交互作用較好解讀
log(f"載入 pairs.csv:{len(df)} 人天,{df['id'].nunique()} 人")

# =====================================================================
# 步驟 3:簡單迴歸
# =====================================================================
log("\n===== 步驟 3:簡單迴歸 =====")
rows = []
fig, axes = plt.subplots(len(MAIN_YS), 2, figsize=(10, 11))
for i, y in enumerate(MAIN_YS):
    for j, x in enumerate(["dur_min", "avg_hr"]):
        sub = df[[y, x]].dropna()
        m = smf.ols(f"{y} ~ {x}", sub).fit()
        rows.append({"Y": y, "X": x, "n": int(m.nobs), "斜率": m.params[x],
                     "SE": m.bse[x], "p": m.pvalues[x], "截距": m.params["Intercept"],
                     "R2": m.rsquared})
        ax = axes[i, j]
        ax.scatter(m.fittedvalues, m.resid, s=12, alpha=0.6)
        ax.axhline(0, color="#999", lw=1)
        ax.set_title(f"{y} ~ {x}", fontsize=10)
        ax.set_xlabel("預測值"); ax.set_ylabel("殘差")
plt.tight_layout()
plt.savefig(OUT / "fig_simple_residuals.png"); plt.close()
simple = pd.DataFrame(rows)
simple.to_csv(OUT / "C1_簡單迴歸.csv", index=False, encoding="utf-8-sig")
log(simple.round(4).to_string(index=False))

# 共線性示範:時長、平均心率、消耗(kcal)三者的 VIF
vx = df[["dur_min", "avg_hr", "kcal"]].dropna()
vx = vx.assign(const=1.0)
vif_demo = pd.DataFrame({
    "變數": ["dur_min", "avg_hr", "kcal"],
    "VIF": [variance_inflation_factor(vx.values, k) for k in range(3)],
})
vif_demo.to_csv(OUT / "C2_VIF示範_含kcal.csv", index=False, encoding="utf-8-sig")
log("\n含 kcal 的 VIF(kcal 與時長、心率高度相關,多元迴歸不放 kcal):")
log(vif_demo.round(2).to_string(index=False))

# =====================================================================
# 步驟 4、5:多元迴歸與模型建立
# =====================================================================
compare_rows, coef_tabs, type_tests, vif_rows, final_info = [], [], [], [], []

for y, label in MAIN_YS.items():
    base = BASELINE[y]
    log(f"\n===== {y}:{label} =====")
    need = [y, "etype", "dur_c", "avg_hr", base, "weekday", "next_exercise", "id"]
    sub = df.dropna(subset=need).copy()
    log(f"完整樣本 n = {len(sub)}(四個模型用同一批資料才能比 AIC)")

    f_ctrl2 = f"dur_c + avg_hr + {base} + C(weekday) + next_exercise"
    forms = {
        "M0 類型": f"{y} ~ {T}",
        "M1 +時長+心率": f"{y} ~ {T} + dur_c + avg_hr",
        "M2 +基準+星期+隔天運動": f"{y} ~ {T} + {f_ctrl2}",
        "M3 +類型×時長": f"{y} ~ {T} + {f_ctrl2} + {T}:dur_c",
    }
    fits = {k: smf.ols(f, sub).fit() for k, f in forms.items()}

    for k, m in fits.items():
        compare_rows.append({"Y": y, "模型": k, "n": int(m.nobs), "參數數": int(m.df_model) + 1,
                             "R2": m.rsquared, "Adj_R2": m.rsquared_adj,
                             "AIC": m.aic, "BIC": m.bic})

    # 類型整體檢定(M2 vs 拿掉類型的模型)、交互作用檢定(M3 vs M2)
    m_notype = smf.ols(f"{y} ~ {f_ctrl2}", sub).fit()
    a_type = anova_lm(m_notype, fits["M2 +基準+星期+隔天運動"])
    a_inter = anova_lm(fits["M2 +基準+星期+隔天運動"], fits["M3 +類型×時長"])
    type_tests.append({"Y": y,
                       "類型整體F_p(控制後)": a_type["Pr(>F)"].iloc[1],
                       "類型F": a_type["F"].iloc[1],
                       "交互作用F_p(M3 vs M2)": a_inter["Pr(>F)"].iloc[1],
                       "交互作用F": a_inter["F"].iloc[1]})

    # M2 係數表(HC3 穩健標準誤)
    m2r = smf.ols(forms["M2 +基準+星期+隔天運動"], sub).fit(cov_type="HC3")
    ci = m2r.conf_int()
    tab = pd.DataFrame({"Y": y, "係數": m2r.params, "SE_HC3": m2r.bse,
                        "p": m2r.pvalues, "CI_low": ci[0], "CI_high": ci[1]})
    tab.index.name = "變數"
    coef_tabs.append(tab.reset_index())

    # VIF(M2)
    m2 = fits["M2 +基準+星期+隔天運動"]
    X = m2.model.exog
    for k, name in enumerate(m2.model.exog_names):
        if name == "Intercept":
            continue
        vif_rows.append({"Y": y, "變數": name, "VIF": variance_inflation_factor(X, k)})

    # 最終模型:AIC 最低者
    best = min(fits, key=lambda k: fits[k].aic)
    mb = fits[best]
    final_info.append({"Y": y, "最終模型": best, "AIC": mb.aic, "Adj_R2": mb.rsquared_adj})
    log(f"AIC 最低的模型:{best}(AIC={mb.aic:.1f},Adj.R²={mb.rsquared_adj:.3f})")
    log(f"控制後類型整體檢定:F={a_type['F'].iloc[1]:.2f},p={a_type['Pr(>F)'].iloc[1]:.4f}")
    log(f"類型×時長交互作用:F={a_inter['F'].iloc[1]:.2f},p={a_inter['Pr(>F)'].iloc[1]:.4f}")
    with open(OUT / f"C_最終模型_{y}.txt", "w", encoding="utf-8") as f:
        f.write(f"{label}\n最終模型:{best}\n公式:{forms[best]}\n\n")
        f.write(str(mb.summary()))

    # 診斷圖:殘差 vs 預測、Q-Q
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(mb.fittedvalues, mb.resid, s=12, alpha=0.6)
    ax[0].axhline(0, color="#999", lw=1)
    ax[0].set_xlabel("預測值"); ax[0].set_ylabel("殘差"); ax[0].set_title("殘差 vs 預測值")
    stats.probplot(mb.resid, dist="norm", plot=ax[1])
    ax[1].set_title("殘差 Q-Q 圖")
    fig.suptitle(f"{y}:{best}", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / f"fig_diag_{y}.png"); plt.close()

pd.DataFrame(compare_rows).to_csv(OUT / "C3_模型比較.csv", index=False, encoding="utf-8-sig")
pd.concat(coef_tabs).to_csv(OUT / "C4_多元迴歸係數_M2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(type_tests).to_csv(OUT / "C5_類型與交互作用檢定.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(vif_rows).to_csv(OUT / "C6_VIF_M2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(final_info).to_csv(OUT / "C7_最終模型.csv", index=False, encoding="utf-8-sig")

(OUT / "C_regression_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
print(f"\n完成,輸出在 {OUT}")
