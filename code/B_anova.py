"""工作 B:敘述統計與單因子 ANOVA(步驟 1 統計部分、步驟 2)。

研究問題:當天運動類型(5 類)不同,隔天恢復程度是否不同?
資料:output/pairs.csv(A 產出,不另外清資料)

流程(每個 Y 各做一次):
  1. 敘述統計:各類型人天、人數、平均、標準差、中位數、95% CI
  2. 前提檢查:Levene(以平均數為中心,即課本版)與 Brown-Forsythe(以中位數為中心)、
     各組 Shapiro-Wilk、殘差 Q-Q 圖
  3. 古典單因子 ANOVA(含 η²、ω²)
  4. Welch ANOVA(變異數不齊時採用)
  5. 事後比較:Tukey HSD(Tukey-Kramer,適用各組 n 不同);
     變異數不齊時另附 Games-Howell 作為主要依據
  6. 補充:Kruskal-Wallis(無母數)
  7. 穩健性:主分析 / 不含 c92e / 不含騎乘 / 純單一類型日,重跑 omnibus 檢定

用法(任何位置皆可):  python code/B_anova.py
輸出: output/B_anova/ 下的 CSV 表、PNG 圖、B_anova_summary.txt
需要: pandas, numpy, scipy, statsmodels, matplotlib
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "B_anova"; OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05

# ---------- 設定 ----------
TYPES = ["CYCLING", "RUNNING", "STRENGTH_TRAINING", "INDOOR_CARDIO", "WALKING"]
ZH = {"CYCLING": "騎乘", "RUNNING": "跑步", "STRENGTH_TRAINING": "肌力",
      "INDOOR_CARDIO": "有氧", "WALKING": "步行"}
# 主要 Y 三個 + 輔助 Y 一個(D14)
YS = {
    "next_rhr":         ("隔天靜息心率", "次/分", "越高越差"),
    "next_bb_morning":  ("隔天上午 body battery", "0-100", "越高越好"),
    "next_stress_mean": ("隔天平均壓力", "0-100", "越高越差"),
    "next_deep_pct":    ("隔天深睡比例(輔助)", "比例", "越高越好"),
}
MAIN_YS = ["next_rhr", "next_bb_morning", "next_stress_mean"]
# 類別色:固定順序(dataviz 預設調色盤前 5 格),類別名稱同時標在 x 軸,不只靠顏色辨識
COLORS = dict(zip(TYPES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "sans-serif"],
    "axes.unicode_minus": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 200,
})

log = []
def note(msg=""):
    log.append(msg); print(msg)

def fmt_p(p):
    """p 值字串,含等號或小於號,例如 p=0.012、p<0.001"""
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"

def fmt_pv(p):
    """只有數字,表格用,例如 0.012、<0.001"""
    return "<0.001" if p < 0.001 else f"{p:.3f}"

# ---------- 讀資料 ----------
p = pd.read_csv(ROOT / "output" / "pairs.csv", encoding="utf-8-sig", parse_dates=["day"])
p["type"] = pd.Categorical(p["type"], categories=TYPES, ordered=True)
p["pid"] = p["id"].str[:4]
note(f"讀入 pairs.csv:{len(p)} 人天,{p.id.nunique()} 人,"
     f"{p.day.min().date()} ~ {p.day.max().date()}")


def groups_of(df, y):
    """回傳 {類型: 該類型 y 的非缺值陣列}"""
    d = df.dropna(subset=[y])
    return {t: d.loc[d.type == t, y].to_numpy(float) for t in TYPES if (d.type == t).any()}


# =====================================================================
# 1. 敘述統計
# =====================================================================
def describe(df):
    rows = []
    for t in TYPES:
        s = df[df.type == t]
        rows.append({"類型": t, "中文": ZH[t], "人天": len(s), "人數": s.id.nunique(),
                     "單一個人最多人天": int(s.groupby("id").size().max()),
                     "最多一人占比": round(s.groupby("id").size().max() / len(s), 3),
                     "混合日": int(s.mixed_day.sum()),
                     "時長平均(分)": round(s.dur_min.mean(), 1),
                     "時長中位數(分)": round(s.dur_min.median(), 1),
                     "運動平均心率": round(s.avg_hr.mean(), 1),
                     "消耗平均(kcal)": round(s.kcal.mean(), 1)})
    tot = {"類型": "合計", "中文": "全部", "人天": len(df), "人數": df.id.nunique(),
           "單一個人最多人天": int(df.groupby("id").size().max()),
           "最多一人占比": round(df.groupby("id").size().max() / len(df), 3),
           "混合日": int(df.mixed_day.sum()),
           "時長平均(分)": round(df.dur_min.mean(), 1),
           "時長中位數(分)": round(df.dur_min.median(), 1),
           "運動平均心率": round(df.avg_hr.mean(), 1),
           "消耗平均(kcal)": round(df.kcal.mean(), 1)}
    return pd.DataFrame(rows + [tot])


def describe_y(df, y):
    rows = []
    d = df.dropna(subset=[y])
    for t in TYPES + ["合計"]:
        s = d if t == "合計" else d[d.type == t]
        v = s[y].to_numpy(float)
        n = len(v); m = v.mean(); sd = v.std(ddof=1); se = sd / np.sqrt(n)
        h = stats.t.ppf(0.975, n - 1) * se
        top = s.groupby("id").size()
        rows.append({"Y": y, "類型": t, "中文": ZH.get(t, "全部"), "n": n,
                     "人數": s.id.nunique(), "最多一人筆數": int(top.max()),
                     "最多一人": top.idxmax()[:4], "平均": m, "標準差": sd, "標準誤": se,
                     "95%CI下限": m - h, "95%CI上限": m + h,
                     "最小": v.min(), "Q1": np.percentile(v, 25), "中位數": np.median(v),
                     "Q3": np.percentile(v, 75), "最大": v.max()})
    return pd.DataFrame(rows)


note("\n" + "=" * 70 + "\n1. 敘述統計\n" + "=" * 70)
desc_sample = describe(p)
desc_sample.to_csv(OUT / "B1_樣本與運動特性_依類型.csv", index=False, encoding="utf-8-sig")
note(desc_sample.to_string(index=False))

desc_y = pd.concat([describe_y(p, y) for y in YS], ignore_index=True)
desc_y.round(3).to_csv(OUT / "B2_敘述統計_各Y依類型.csv", index=False, encoding="utf-8-sig")
for y in YS:
    note(f"\n[{y}] {YS[y][0]}({YS[y][2]})")
    note(desc_y[desc_y.Y == y].drop(columns="Y").round(2).to_string(index=False))


# =====================================================================
# 2-6. 前提檢查、ANOVA、Welch、事後比較、Kruskal-Wallis
# =====================================================================
def classic_anova(g):
    allv = np.concatenate(list(g.values())); gm = allv.mean()
    k = len(g); N = len(allv)
    ssb = sum(len(v) * (v.mean() - gm) ** 2 for v in g.values())
    ssw = sum(((v - v.mean()) ** 2).sum() for v in g.values())
    sst = ssb + ssw
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw; pv = stats.f.sf(F, dfb, dfw)
    return dict(SSB=ssb, SSW=ssw, SST=sst, dfB=dfb, dfW=dfw, MSB=msb, MSW=msw, F=F, p=pv,
                eta2=ssb / sst, omega2=max((ssb - dfb * msw) / (sst + msw), 0.0), N=N, k=k)


def omnibus(df, y):
    g = groups_of(df, y)
    vals = list(g.values())
    lev_mean = stats.levene(*vals, center="mean")
    lev_med = stats.levene(*vals, center="median")
    a = classic_anova(g)
    w = anova_oneway(vals, use_var="unequal", welch_correction=True)
    kw = stats.kruskal(*vals)
    return g, dict(
        Y=y, N=a["N"], k=a["k"],
        Levene_W=lev_mean.statistic, Levene_p=lev_mean.pvalue,
        BF_W=lev_med.statistic, BF_p=lev_med.pvalue,
        ANOVA_F=a["F"], ANOVA_df1=a["dfB"], ANOVA_df2=a["dfW"], ANOVA_p=a["p"],
        eta2=a["eta2"], omega2=a["omega2"],
        Welch_F=float(w.statistic), Welch_df1=float(w.df[0]), Welch_df2=float(w.df[1]),
        Welch_p=float(w.pvalue),
        KW_H=kw.statistic, KW_p=kw.pvalue,
    ), a


def games_howell(g):
    rows = []
    k = len(g)
    for a_, b_ in combinations(g, 2):
        x, z = g[a_], g[b_]
        n1, n2 = len(x), len(z)
        v1, v2 = x.var(ddof=1) / n1, z.var(ddof=1) / n2
        diff = z.mean() - x.mean()
        se = np.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
        q = abs(diff) / se * np.sqrt(2)
        pv = stats.studentized_range.sf(q, k, df)
        crit = stats.studentized_range.ppf(1 - ALPHA, k, df) / np.sqrt(2)
        rows.append({"group1": a_, "group2": b_, "meandiff(2-1)": diff, "se": se, "df": df,
                     "lower": diff - crit * se, "upper": diff + crit * se,
                     "p_adj": min(pv, 1.0), "reject": pv < ALPHA})
    return pd.DataFrame(rows)


def tukey(df, y):
    d = df.dropna(subset=[y])
    res = pairwise_tukeyhsd(d[y].to_numpy(float), d["type"].astype(str).to_numpy(), alpha=ALPHA)
    t = pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])
    t = t.rename(columns={"meandiff": "meandiff(2-1)", "p-adj": "p_adj"})
    # 依 TYPES 順序整理 group1/group2,差值方向維持 group2 - group1
    order = {x: i for i, x in enumerate(TYPES)}
    flip = t.apply(lambda r: order[r.group1] > order[r.group2], axis=1)
    for c1, c2 in [("group1", "group2")]:
        t.loc[flip, [c1, c2]] = t.loc[flip, [c2, c1]].to_numpy()
    t.loc[flip, "meandiff(2-1)"] *= -1
    lo, up = t.loc[flip, "lower"].copy(), t.loc[flip, "upper"].copy()
    t.loc[flip, "lower"], t.loc[flip, "upper"] = -up, -lo
    t["_o"] = t.group1.map(order) * 10 + t.group2.map(order)
    return t.sort_values("_o").drop(columns="_o").reset_index(drop=True)


note("\n" + "=" * 70 + "\n2. 前提檢查與單因子 ANOVA(主分析,321 人天)\n" + "=" * 70)
omni_rows, anova_tables, posthoc_all, resid_store = [], [], [], {}
for y in YS:
    g, o, a = omnibus(p, y)
    omni_rows.append(o)
    # 古典 ANOVA 表
    anova_tables.append(pd.DataFrame([
        {"Y": y, "來源": "組間(運動類型)", "SS": a["SSB"], "df": a["dfB"], "MS": a["MSB"],
         "F": a["F"], "p": a["p"], "eta2": a["eta2"], "omega2": a["omega2"]},
        {"Y": y, "來源": "組內(誤差)", "SS": a["SSW"], "df": a["dfW"], "MS": a["MSW"],
         "F": np.nan, "p": np.nan, "eta2": np.nan, "omega2": np.nan},
        {"Y": y, "來源": "總和", "SS": a["SST"], "df": a["dfB"] + a["dfW"], "MS": np.nan,
         "F": np.nan, "p": np.nan, "eta2": np.nan, "omega2": np.nan}]))
    # 常態性:各組 Shapiro 與殘差
    resid = np.concatenate([v - v.mean() for v in g.values()])
    resid_store[y] = resid
    sh = {t: stats.shapiro(v).pvalue for t, v in g.items()}
    o["Shapiro_resid_p"] = stats.shapiro(resid).pvalue
    for t in TYPES:
        o[f"Shapiro_p_{t}"] = sh[t]
    unequal = o["Levene_p"] < ALPHA or o["BF_p"] < ALPHA
    o["變異數同質"] = "否" if unequal else "是"
    o["採用檢定"] = "Welch ANOVA" if unequal else "古典 ANOVA"
    o["採用p值"] = o["Welch_p"] if unequal else o["ANOVA_p"]
    o["結論"] = "類型間有顯著差異" if o["採用p值"] < ALPHA else "未達顯著"
    o["事後比較主要依據"] = "Games-Howell" if unequal else "Tukey HSD"

    tk = tukey(p, y); tk.insert(0, "方法", "Tukey HSD"); tk.insert(0, "Y", y)
    gh = games_howell(g); gh.insert(0, "方法", "Games-Howell"); gh.insert(0, "Y", y)
    posthoc_all += [tk, gh]

    note(f"\n[{y}] {YS[y][0]},N={o['N']}")
    note(f"  Levene(平均數中心) W={o['Levene_W']:.3f}, {fmt_p(o['Levene_p'])};"
         f" Brown-Forsythe(中位數中心) W={o['BF_W']:.3f}, {fmt_p(o['BF_p'])}"
         f" -> 變異數同質:{o['變異數同質']}")
    note("  Shapiro 各組 p:" + ", ".join(f"{ZH[t]} {fmt_pv(sh[t])}" for t in TYPES)
         + f";殘差 {fmt_p(o['Shapiro_resid_p'])}")
    note(f"  古典 ANOVA F({a['dfB']}, {a['dfW']})={a['F']:.3f}, {fmt_p(a['p'])},"
         f" η²={a['eta2']:.3f}, ω²={a['omega2']:.3f}")
    note(f"  Welch ANOVA F({o['Welch_df1']:.0f}, {o['Welch_df2']:.1f})={o['Welch_F']:.3f},"
         f" {fmt_p(o['Welch_p'])}")
    note(f"  Kruskal-Wallis H={o['KW_H']:.3f}, {fmt_p(o['KW_p'])}")
    note(f"  => 採用 {o['採用檢定']}:{o['結論']}(事後比較看 {o['事後比較主要依據']})")
    main_ph = gh if unequal else tk
    sig = main_ph[main_ph.reject.astype(bool)]
    if len(sig):
        for _, r in sig.iterrows():
            note(f"     {ZH[r.group2]} - {ZH[r.group1]} = {float(r['meandiff(2-1)']):+.2f}"
                 f",{fmt_p(float(r.p_adj))}")
    else:
        note("     兩兩比較皆未達顯著")

omni = pd.DataFrame(omni_rows)
omni.round(4).to_csv(OUT / "B3_前提檢查與ANOVA總表.csv", index=False, encoding="utf-8-sig")
pd.concat(anova_tables).round(4).to_csv(OUT / "B4_古典ANOVA表.csv", index=False, encoding="utf-8-sig")
posthoc = pd.concat(posthoc_all, ignore_index=True)
for c in ["meandiff(2-1)", "lower", "upper", "p_adj", "se", "df"]:
    posthoc[c] = pd.to_numeric(posthoc[c], errors="coerce")
posthoc["group1_中文"] = posthoc.group1.map(ZH); posthoc["group2_中文"] = posthoc.group2.map(ZH)
posthoc.round(4).to_csv(OUT / "B5_事後比較_Tukey與GamesHowell.csv", index=False, encoding="utf-8-sig")


# =====================================================================
# 7. 穩健性:四個樣本版本重跑 omnibus
# =====================================================================
note("\n" + "=" * 70 + "\n3. 穩健性對照(omnibus 檢定;D 可直接引用)\n" + "=" * 70)
SUBSETS = {
    "主分析": p,
    "不含 c92e": p[p.pid != "c92e"],
    "不含騎乘": p[p.type != "CYCLING"],
    "純單一類型日": p[p.mixed_day == 0],
}
rob = []
for name, df in SUBSETS.items():
    for y in MAIN_YS:
        _, o, _ = omnibus(df, y)
        unequal = o["Levene_p"] < ALPHA or o["BF_p"] < ALPHA
        use_p = o["Welch_p"] if unequal else o["ANOVA_p"]
        rob.append({"樣本": name, "Y": y, "N": o["N"], "組數": o["k"],
                    "Levene_p": o["Levene_p"], "BF_p": o["BF_p"],
                    "ANOVA_F": o["ANOVA_F"], "ANOVA_p": o["ANOVA_p"], "eta2": o["eta2"],
                    "Welch_F": o["Welch_F"], "Welch_p": o["Welch_p"], "KW_p": o["KW_p"],
                    "採用檢定": "Welch" if unequal else "古典",
                    "結論": "顯著" if use_p < ALPHA else "不顯著"})
rob = pd.DataFrame(rob)
rob.round(4).to_csv(OUT / "B6_穩健性對照_omnibus.csv", index=False, encoding="utf-8-sig")
pivot = rob.pivot(index="Y", columns="樣本", values="結論")[list(SUBSETS)]
note(rob.assign(**{c: rob[c].map(fmt_pv) for c in ["Levene_p", "ANOVA_p", "Welch_p", "KW_p"]})
     [["樣本", "Y", "N", "組數", "Levene_p", "ANOVA_p", "eta2", "Welch_p", "KW_p", "採用檢定", "結論"]]
     .round(3).to_string(index=False))
note("\n結論是否一致:\n" + pivot.to_string())

# 不含騎乘時的事後比較(騎乘 Y 值 9 成以上來自同一人,看剩下 4 類之間的差異)
note("\n[不含騎乘] 事後比較(依 Levene 選 Tukey 或 Games-Howell):")
nc = SUBSETS["不含騎乘"]; ph_nc = []
for y in MAIN_YS:
    g_nc = groups_of(nc, y)
    r = rob[(rob.樣本 == "不含騎乘") & (rob.Y == y)].iloc[0]
    if r.採用檢定 == "Welch":
        t_ = games_howell(g_nc); m_ = "Games-Howell"
    else:
        t_ = tukey(nc, y); m_ = "Tukey HSD"
    t_.insert(0, "方法", m_); t_.insert(0, "Y", y); ph_nc.append(t_)
    t_["reject"] = t_["reject"].astype(bool)
    sig = t_[t_.reject]
    note(f"  {y}({m_},omnibus {r.結論}):" + ("; ".join(
        f"{ZH[a]}-{ZH[b]}={float(d):+.2f}({fmt_p(float(pp))})"
        for a, b, d, pp in zip(sig.group2, sig.group1, sig["meandiff(2-1)"], sig.p_adj))
        if len(sig) else "兩兩皆不顯著"))
ph_nc = pd.concat(ph_nc, ignore_index=True)
for c in ["meandiff(2-1)", "lower", "upper", "p_adj"]:
    ph_nc[c] = pd.to_numeric(ph_nc[c], errors="coerce")
ph_nc.round(4).to_csv(OUT / "B8_事後比較_不含騎乘.csv", index=False, encoding="utf-8-sig")

# 騎乘 = b2ce?比較 b2ce 在不同類型的值,以及其他人的騎乘日
note("\n[個人效果檢查] b2ce 各類型 vs 其他人:")
chk_cols = MAIN_YS + ["today_rhr", "next_sleep_h"]
chk = pd.concat([
    p[p.pid == "b2ce"].groupby("type", observed=True)[chk_cols].agg(["count", "mean"])
      .set_axis([f"{c}_{s_}" for c, s_ in
                 p[p.pid == "b2ce"].groupby("type", observed=True)[chk_cols].agg(["count", "mean"]).columns], axis=1)
      .assign(對象="b2ce").reset_index(),
    p[(p.pid != "b2ce") & (p.type == "CYCLING")].assign(type="CYCLING").groupby("type", observed=True)[chk_cols]
      .agg(["count", "mean"]).pipe(lambda t: t.set_axis([f"{c}_{s_}" for c, s_ in t.columns], axis=1))
      .assign(對象="其他人的騎乘日").reset_index(),
    p[p.pid != "b2ce"][chk_cols].agg(["count", "mean"]).T.stack().to_frame().T
      .pipe(lambda t: t.set_axis([f"{c}_{s_}" for c, s_ in t.columns], axis=1))
      .assign(對象="b2ce 以外全部", type="全部"),
], ignore_index=True)
chk = chk[["對象", "type"] + [c for c in chk.columns if c not in ("對象", "type")]]
chk.round(2).to_csv(OUT / "B9_個人效果檢查_b2ce.csv", index=False, encoding="utf-8-sig")
note(chk[["對象", "type"] + [f"{c}_mean" for c in chk_cols] + ["next_rhr_count"]].round(1).to_string(index=False))

# 各樣本平均(看方向是否改變)
rob_means = (pd.concat([df.assign(樣本=name) for name, df in SUBSETS.items()])
             .groupby(["樣本", "type"], observed=True)[MAIN_YS].mean().round(2))
rob_means.to_csv(OUT / "B7_穩健性_各樣本類型平均.csv", encoding="utf-8-sig")


# =====================================================================
# 圖
# =====================================================================
def style_ax(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def boxplot(ax, y):
    g = groups_of(p, y)
    data = [g[t] for t in TYPES]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=2), whiskerprops=dict(color=INK2, lw=1.2),
                    capprops=dict(color=INK2, lw=1.2), boxprops=dict(lw=1.2, edgecolor=INK2))
    for patch, t in zip(bp["boxes"], TYPES):
        patch.set_facecolor(COLORS[t]); patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, t in enumerate(TYPES, 1):
        x = i + rng.uniform(-0.16, 0.16, len(g[t]))
        ax.scatter(x, g[t], s=14, color=COLORS[t], edgecolor="white", lw=0.5, zorder=3)
        ax.scatter(i, g[t].mean(), marker="D", s=40, color="white", edgecolor=INK, lw=1.4, zorder=4)
    ax.set_xticks(range(1, 6), [f"{ZH[t]}\nn={len(g[t])}" for t in TYPES])
    ax.set_ylabel(f"{YS[y][0]}({YS[y][1]})")
    o = omni.set_index("Y").loc[y]
    ax.set_title(f"{YS[y][0]}:{o['採用檢定']} {fmt_p(o['採用p值'])}", loc="left",
                 fontsize=11, color=INK)
    style_ax(ax)


def meanplot(ax, y):
    d = desc_y[(desc_y.Y == y) & (desc_y.類型 != "合計")].set_index("類型").loc[TYPES]
    grand = desc_y[(desc_y.Y == y) & (desc_y.類型 == "合計")].平均.iloc[0]
    x = np.arange(1, 6)
    ax.hlines(grand, 0.5, 5.35, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(5.45, grand, f"總平均 {grand:.1f}" if y != "next_deep_pct" else f"總平均 {grand:.3f}",
            va="center", ha="left", fontsize=8.5, color=INK2)
    ax.plot(x, d.平均, color="#9c9c9c", lw=1, zorder=2)
    for i, t in enumerate(TYPES):
        ax.errorbar(x[i], d.平均[t], yerr=[[d.平均[t] - d["95%CI下限"][t]], [d["95%CI上限"][t] - d.平均[t]]],
                    fmt="o", ms=8, color=COLORS[t], ecolor=COLORS[t], elinewidth=2, capsize=5,
                    mec="white", mew=1.2, zorder=3)
    ax.set_xticks(x, [f"{ZH[t]}\nn={int(d.n[t])}" for t in TYPES])
    ax.set_xlim(0.5, 6.3)
    ax.set_ylabel(f"{YS[y][0]} 平均 ± 95% CI")
    o = omni.set_index("Y").loc[y]
    ax.set_title(f"{YS[y][0]}:{o['採用檢定']} {fmt_p(o['採用p值'])}", loc="left",
                 fontsize=11, color=INK)
    style_ax(ax)


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig)


for y in YS:
    fig, ax = plt.subplots(figsize=(7, 4.6)); boxplot(ax, y)
    ax.text(0, -0.2, "箱 = Q1~Q3,粗線 = 中位數,◇ = 平均,點 = 每個人天", transform=ax.transAxes,
            fontsize=8, color=INK2)
    save(fig, f"fig_box_{y}.png")
    fig, ax = plt.subplots(figsize=(7, 4.6)); meanplot(ax, y); save(fig, f"fig_mean_{y}.png")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, y in zip(axes.flat, YS): boxplot(ax, y)
fig.suptitle("各運動類型的隔天恢復指標(箱型圖;◇ = 平均)", x=0.01, ha="left", fontsize=13, color=INK)
save(fig, "fig_box_all.png")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, y in zip(axes.flat, YS): meanplot(ax, y)
fig.suptitle("各運動類型的隔天恢復指標平均與 95% 信賴區間", x=0.01, ha="left", fontsize=13, color=INK)
save(fig, "fig_mean_all.png")

# 殘差 Q-Q 圖(常態性)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, y in zip(axes, YS):
    (osm, osr), (sl, ic, _) = stats.probplot(resid_store[y], dist="norm")
    ax.scatter(osm, osr, s=10, color="#257de0", alpha=0.7)
    ax.plot(osm, sl * osm + ic, color=INK2, lw=1.2)
    ax.set_title(f"{YS[y][0]}\nShapiro {fmt_p(omni.set_index('Y').loc[y, 'Shapiro_resid_p'])}",
                 fontsize=10, loc="left")
    ax.set_xlabel("理論分位數"); style_ax(ax)
axes[0].set_ylabel("ANOVA 殘差")
save(fig, "fig_qq_residuals.png")

# 事後比較信賴區間圖(主要依據的方法)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, y in zip(axes, YS):
    method = omni.set_index("Y").loc[y, "事後比較主要依據"]
    d = posthoc[(posthoc.Y == y) & (posthoc.方法 == method)].reset_index(drop=True)
    yy = np.arange(len(d))[::-1]
    for i, r in d.iterrows():
        c = INK if r.reject else "#9c9c9c"
        ax.plot([r.lower, r.upper], [yy[i]] * 2, color=c, lw=2)
        ax.plot(r["meandiff(2-1)"], yy[i], "o", color=c, ms=6)
    ax.axvline(0, color="#ec4647", lw=1, ls="--")
    ax.set_yticks(yy, [f"{ZH[a]} - {ZH[b]}" for a, b in zip(d.group2, d.group1)])
    ax.set_title(f"{YS[y][0]}\n{method}(黑 = 顯著)", fontsize=10, loc="left")
    ax.set_xlabel("平均差與 95% 同時信賴區間"); ax.xaxis.grid(True, color=GRID); ax.tick_params(length=0)
save(fig, "fig_posthoc_ci.png")

# ---------- 摘要檔 ----------
(OUT / "B_anova_summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\n輸出完成:{OUT}")
