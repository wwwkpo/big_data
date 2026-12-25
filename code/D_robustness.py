"""工作 D:M2 迴歸的穩健性檢查。

基準:工作 C 的 M2(參照組 WALKING、weekday 參照 0 = 週一、HC3、各 Y 完整樣本、不補值)
資料:output/pairs.csv(唯讀);另讀 C4、C5、C7 核對基準,不修改 A/B/C 的任何檔案
版本:主分析 / 不含 c92e / 不含騎乘 / 純單一類型日 / 個人固定效應 / 不含騎乘 + 個人固定效應

HC3 與槓桿值 = 1 的觀察值:
  加入 C(id) 後,只有一筆資料的人會被自己的虛擬變數完全配適(殘差 0、槓桿值 1),
  HC3 要除以 (1-h)^2,變成 0/0。這些列對其餘係數沒有資訊,所以先移除再估計;
  其餘係數、殘差平方和、殘差自由度都不變。表中同時列出「完整樣本 n」與「估計用 n」。

用法:  python code/D_robustness.py
輸出:  output/D_robustness/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
C_DIR = ROOT / "output" / "C_regression"
OUT = ROOT / "output" / "D_robustness"
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = {
    "next_rhr": "today_rhr",
    "next_bb_morning": "today_stress",
    "next_stress_mean": "today_stress",
}
TYPES = ["WALKING", "CYCLING", "INDOOR_CARDIO", "RUNNING", "STRENGTH_TRAINING"]
ZH = {"WALKING": "步行", "CYCLING": "騎乘", "INDOOR_CARDIO": "有氧",
      "RUNNING": "跑步", "STRENGTH_TRAINING": "肌力"}
T = 'C(etype, Treatment(reference="WALKING"))'
M2_NAME = "M2 +基準+星期+隔天運動"

# 標記門檻(描述性,不是檢定)
SE_RATIO_MAX = 1.5    # HC3 標準誤 ÷ 同 Y 主分析標準誤
VIF_MAX = 10
TOP_SHARE_MAX = 0.5   # 單一個人占該類型係數識別資訊的比例
MIN_SWITCHERS = 3     # 同時有該類型與其他類型的人數,少於此數就標記

VERSIONS = [  # 名稱, 篩選, 是否加 C(id)
    ("V0 主分析", lambda d: d, False),
    ("V1 不含c92e", lambda d: d[~d["id"].str.startswith("c92e")], False),
    ("V2 不含騎乘", lambda d: d[d["etype"] != "CYCLING"], False),
    ("V3 純單一類型日", lambda d: d[d["mixed_day"] == 0], False),
    ("V4 個人固定效應", lambda d: d, True),
    ("V5 不含騎乘+個人固定效應", lambda d: d[d["etype"] != "CYCLING"], True),
]

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


def term(t):
    return f"{T}[T.{t}]"


def drop_saturated(formula, d):
    """反覆移除槓桿值 = 1 的列,回傳 (估計用資料, 被移除的列)。"""
    keep, removed = d, []
    while True:
        h = smf.ols(formula, keep).fit().get_influence().hat_matrix_diag
        bad = h > 1 - 1e-8
        if not bad.any():
            return keep, (pd.concat(removed) if removed else d.iloc[:0])
        removed.append(keep[bad])
        keep = keep[~bad]


def identification(m, name, ids):
    """把某欄對其餘欄迴歸,回傳 VIF 與各人在殘差平方和中的占比。
    殘差平方和就是估計該係數可用的資訊;集中在一人,係數就等於在描述那個人。"""
    X, k = m.model.exog, m.model.exog_names.index(name)
    x, others = X[:, k], np.delete(X, k, axis=1)
    r = x - others @ np.linalg.lstsq(others, x, rcond=None)[0]
    rss, tss = (r ** 2).sum(), ((x - x.mean()) ** 2).sum()
    if rss < 1e-8 * tss:
        return np.inf, None
    share = pd.Series(r ** 2, index=ids).groupby(level=0).sum() / rss
    return tss / rss, share.sort_values(ascending=False)


df = pd.read_csv(ROOT / "output" / "pairs.csv", encoding="utf-8-sig")
df = df.rename(columns={"type": "etype"})
df["dur_c"] = df["dur_min"] - df["dur_min"].mean()   # 一律用全體平均,各版本相同
df["pid"] = df["id"].str[:4]
assert df["pid"].nunique() == df["id"].nunique(), "id 前 4 碼不唯一"
log(f"載入 pairs.csv:{len(df)} 人天,{df['id'].nunique()} 人;dur_min 平均 {df['dur_min'].mean():.4f}")

sample_rows, test_rows, coef_rows, flag_rows = [], [], [], []

for y, base in BASELINE.items():
    need = [y, "etype", "dur_c", "avg_hr", base, "weekday", "next_exercise", "id"]
    full = df.dropna(subset=need)
    se_main = {}
    for ver, pick, fe in VERSIONS:
        d = pick(full).copy()
        ctrl = f"dur_c + avg_hr + {base} + C(weekday) + next_exercise" + (" + C(id)" if fe else "")
        formula = f"{y} ~ {T} + {ctrl}"
        est, removed = drop_saturated(formula, d)

        m = smf.ols(formula, est).fit()
        r = smf.ols(formula, est).fit(cov_type="HC3")
        h_max = m.get_influence().hat_matrix_diag.max()
        n_par, rank = m.model.exog.shape[1], np.linalg.matrix_rank(m.model.exog)
        present = [t for t in TYPES[1:] if term(t) in m.params.index]

        sample_rows.append({
            "Y": y, "版本": ver, "完整樣本n": len(d), "估計用n": len(est),
            "人數": d["id"].nunique(), "估計用人數": est["id"].nunique(),
            "移除的飽和列": ";".join(f"{a}/{b}/{c}" for a, b, c in
                                zip(removed["pid"], removed["day"], removed["etype"])),
            **{f"n_{t}": int((d["etype"] == t).sum()) for t in TYPES},
            **{f"估計用n_{t}": int((est["etype"] == t).sum()) for t in TYPES},
        })

        # 類型整體檢定:OLS 巢狀 F、HC3 Wald(F 型與卡方型)
        a = anova_lm(smf.ols(f"{y} ~ {ctrl}", est).fit(), m)
        R = np.zeros((len(present), n_par))
        for i, t in enumerate(present):
            R[i, m.model.exog_names.index(term(t))] = 1
        wf = r.wald_test(R, use_f=True, scalar=True)
        wc = r.wald_test(R, use_f=False, scalar=True)
        test_rows.append({
            "Y": y, "版本": ver, "n": len(est), "df1": len(present), "df2": int(m.df_resid),
            "OLS_F": a["F"].iloc[1], "OLS_p": a["Pr(>F)"].iloc[1],
            "HC3_Wald_F": float(wf.statistic), "HC3_Wald_F_p": float(wf.pvalue),
            "HC3_Wald_chi2": float(wc.statistic), "HC3_Wald_chi2_p": float(wc.pvalue),
            "Adj_R2": m.rsquared_adj, "參數數": n_par, "矩陣秩": int(rank), "最大槓桿值": h_max,
        })

        ci = r.conf_int()
        for name in r.params.index:
            coef_rows.append({"Y": y, "版本": ver, "變數": name, "係數": r.params[name],
                              "SE_HC3": r.bse[name], "p_HC3": r.pvalues[name],
                              "CI_low": ci.loc[name, 0], "CI_high": ci.loc[name, 1],
                              "SE_OLS": m.bse[name], "p_OLS": m.pvalues[name]})

        # 類型係數的可估計性與集中度
        types_per_id = est.groupby("id")["etype"].agg(set)
        for t in present:
            name, se = term(t), r.bse[term(t)]
            if ver == "V0 主分析":
                se_main[t] = se
            vif, share = identification(m, name, est["pid"].values)
            nt = est.loc[est["etype"] == t, "pid"].value_counts()
            switch = sum(t in s and len(s) > 1 for s in types_per_id)
            ratio = se / se_main[t]
            flags = []
            if share is None or rank < n_par:
                flags.append("共線/奇異,無法可靠估計")
            if not np.isfinite(se):
                flags.append("標準誤無法計算")
            if ratio >= SE_RATIO_MAX:
                flags.append(f"標準誤為主分析的{ratio:.1f}倍")
            if vif >= VIF_MAX:
                flags.append(f"VIF={vif:.1f}")
            if nt.iloc[0] / nt.sum() >= TOP_SHARE_MAX:
                flags.append(f"樣本集中:{nt.index[0]} {nt.iloc[0]}/{nt.sum()}")
            if share is not None and share.iloc[0] >= TOP_SHARE_MAX:
                flags.append(f"識別資訊集中:{share.index[0]} {share.iloc[0]:.0%}")
            if fe and switch < MIN_SWITCHERS:
                flags.append(f"只有{switch}人可作組內比較")
            flag_rows.append({
                "Y": y, "版本": ver, "類型": t, "係數": r.params[name], "SE_HC3": se,
                "SE÷主分析SE": ratio, "VIF": vif, "該類型n": int(nt.sum()), "該類型人數": len(nt),
                "樣本最多者": nt.index[0], "樣本最多者占比": nt.iloc[0] / nt.sum(),
                "識別資訊最多者": share.index[0] if share is not None else "",
                "識別資訊最多者占比": share.iloc[0] if share is not None else np.nan,
                "有該類型且有其他類型的人數": switch, "標記": ";".join(flags),
            })

samples, tests = pd.DataFrame(sample_rows), pd.DataFrame(test_rows)
coefs, flags = pd.DataFrame(coef_rows), pd.DataFrame(flag_rows)
# 輸出只保留 4 碼匿名代號(前 4 碼唯一,已於上方確認)
coefs["變數"] = coefs["變數"].str.replace(r"^(C\(id\)\[T\.[^\]]{4})[^\]]*\]$", r"\1]", regex=True)

# ---------- 核對:主分析必須重現 C 的 C4、C5 ----------
c4 = pd.read_csv(C_DIR / "C4_多元迴歸係數_M2.csv", encoding="utf-8-sig")
chk = coefs[coefs["版本"] == "V0 主分析"].merge(c4, on=["Y", "變數"], suffixes=("", "_C"))
assert len(chk) == len(c4), "主分析與 C4 的係數列數不符"
for a, b in [("係數", "係數_C"), ("SE_HC3", "SE_HC3_C"), ("p_HC3", "p")]:
    assert np.allclose(chk[a], chk[b], rtol=1e-6, atol=1e-8), f"主分析與 C4 不一致:{a}"
c5 = pd.read_csv(C_DIR / "C5_類型與交互作用檢定.csv", encoding="utf-8-sig").set_index("Y")
v0 = tests[tests["版本"] == "V0 主分析"].set_index("Y")
assert np.allclose(v0["OLS_F"], c5.loc[v0.index, "類型F"], rtol=1e-6), "主分析與 C5 的 F 不一致"
log("核對通過:V0 主分析重現 C4 的全部係數、HC3 標準誤、p 值與 C5 的類型 F")

# ---------- 彙整表 ----------
summ = samples[["Y", "版本", "完整樣本n", "估計用n", "人數"]].merge(
    tests[["Y", "版本", "OLS_F", "OLS_p", "HC3_Wald_F", "HC3_Wald_F_p", "Adj_R2"]], on=["Y", "版本"])
for t in TYPES[1:]:
    c = coefs[coefs["變數"] == term(t)][["Y", "版本", "係數", "SE_HC3", "CI_low", "CI_high", "p_HC3"]]
    f = flags[flags["類型"] == t][["Y", "版本", "標記"]]
    c = c.merge(f, on=["Y", "版本"])
    c.columns = ["Y", "版本"] + [f"{ZH[t]}_{x}" for x in c.columns[2:]]
    summ = summ.merge(c, on=["Y", "版本"], how="left")
    main = summ["Y"].map(summ[summ["版本"] == "V0 主分析"].set_index("Y")[f"{ZH[t]}_係數"])
    summ[f"{ZH[t]}_係數變化"] = summ[f"{ZH[t]}_係數"] - main

# ---------- C 的最終模型落差 ----------
c3 = pd.read_csv(C_DIR / "C3_模型比較.csv", encoding="utf-8-sig")
c7 = pd.read_csv(C_DIR / "C7_最終模型.csv", encoding="utf-8-sig").set_index("Y")
gap_rows = []
for y in BASELINE:
    s = c3[c3["Y"] == y].set_index("模型")
    m3 = "M3 +類型×時長"
    gap_rows.append({"Y": y, "C7輸出的最終模型": c7.loc[y, "最終模型"], "工作C文件決定": M2_NAME,
                     "一致": c7.loc[y, "最終模型"] == M2_NAME,
                     "AIC_M2": s.loc[M2_NAME, "AIC"], "AIC_M3": s.loc[m3, "AIC"],
                     "BIC_M2": s.loc[M2_NAME, "BIC"], "BIC_M3": s.loc[m3, "BIC"],
                     "交互作用p": c5.loc[y, "交互作用F_p(M3 vs M2)"]})
gap = pd.DataFrame(gap_rows)

for name, tab in [("D0_彙整表", summ), ("D1_樣本數", samples), ("D2_類型整體檢定", tests),
                  ("D3_全部係數_HC3", coefs), ("D4_類型係數標記", flags),
                  ("D5_最終模型落差註記", gap)]:
    tab.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

# ---------- 文字摘要 ----------
def p_(v):
    return "<0.0001" if v < 0.0001 else f"{v:.4f}"


for y in BASELINE:
    log(f"\n===== {y} =====")
    for ver, _, _ in VERSIONS:
        s = samples[(samples["Y"] == y) & (samples["版本"] == ver)].iloc[0]
        t = tests[(tests["Y"] == y) & (tests["版本"] == ver)].iloc[0]
        log(f"\n[{ver}] 完整樣本 n={s['完整樣本n']},估計用 n={s['估計用n']},{s['人數']} 人;"
            + "、".join(f"{ZH[k]} {s[f'n_{k}']}" for k in TYPES))
        if s["移除的飽和列"]:
            log(f"  移除槓桿值 1 的列:{s['移除的飽和列']}")
        log(f"  類型整體:OLS F({t['df1']},{t['df2']})={t['OLS_F']:.2f}, p={p_(t['OLS_p'])};"
            f"HC3 Wald F={t['HC3_Wald_F']:.2f}, p={p_(t['HC3_Wald_F_p'])};Adj.R²={t['Adj_R2']:.3f}")
        for _, f in flags[(flags["Y"] == y) & (flags["版本"] == ver)].iterrows():
            c = coefs[(coefs["Y"] == y) & (coefs["版本"] == ver)
                      & (coefs["變數"] == term(f["類型"]))].iloc[0]
            log(f"  {ZH[f['類型']]}:{c['係數']:+.2f} [{c['CI_low']:.2f}, {c['CI_high']:.2f}] "
                f"p={p_(c['p_HC3'])}" + (f"  ※{f['標記']}" if f["標記"] else ""))

g = gap[gap["Y"] == "next_bb_morning"].iloc[0]
log("\n===== 報告需註明:next_bb_morning 的最終模型落差 =====")
log(f"C7 與 C_最終模型_next_bb_morning.txt(及診斷圖)為「{g['C7輸出的最終模型']}」,因 C 的腳本自動取 AIC 最低者;")
log("工作 C 的結果文件則決定三個 Y 統一採用 M2。本腳本以 M2 為準。")
log(f"AIC:M2 {g['AIC_M2']:.1f}、M3 {g['AIC_M3']:.1f};BIC:M2 {g['BIC_M2']:.1f}、M3 {g['BIC_M3']:.1f};"
    f"交互作用 p={g['交互作用p']:.4f}")
log("\n註:")
log("1. 係數為相對於步行的差異,CI 與 p 用 HC3(常態近似,與 C4 相同)。HC3 不處理同一人多筆資料的相關。")
log("2. 識別資訊占比:類型虛擬變數扣除其他變數後,殘差平方和中單一個人所占比例。")
log(f"3. 標記門檻:SE ≥ 主分析 {SE_RATIO_MAX} 倍、VIF ≥ {VIF_MAX}、樣本或識別資訊單人占比 ≥ {TOP_SHARE_MAX:.0%}、"
    f"固定效應版可作組內比較者 < {MIN_SWITCHERS} 人。")
log("4. 各版本未做多重檢定校正。")
(OUT / "D_robustness_summary.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print(f"\n完成,輸出在 {OUT}")
