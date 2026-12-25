"""建立「當天運動 -> 隔天恢復」配對表 pairs.csv。
所有規則對應《資料處理決策紀錄.md》(D1-D15)。

用法(任何位置皆可):  python code/build_pairs.py
輸出: output/pairs.csv, output/pairs_summary.txt
需要: pandas, numpy
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Garmin20261204"
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
rd = lambda n, **k: pd.read_csv(DATA / n, encoding="utf-8-sig", **k)

TZ = 28800                                   # D10 台灣 UTC+8
TOP = ["CYCLING", "RUNNING", "STRENGTH_TRAINING", "WALKING", "INDOOR_CARDIO"]   # D1
MIN_DUR, MAX_DUR = 3, 600                    # D13-1、D13-2(分鐘)
DATA_START = pd.Timestamp("2026-07-01")      # D13-3 手環資料涵蓋期間起點
RHR_MAX = 100                                # D13-4 靜息心率 >100 設缺值

log = []                                     # 摘要檔內容
def note(msg): log.append(msg); print(msg)

# D4 日期:時間戳記 + 時區偏移,不用 date 欄位
local_date = lambda start, off: pd.to_datetime(start + off, unit="s").dt.normalize()

# ---------- 1. 運動場次 ----------
a = rd("activities.csv"); m = rd("manuallyUpdatedActivities.csv")
a["source"] = "auto"; m["source"] = "manual"
s = pd.concat([a, m], ignore_index=True).drop_duplicates("summaryId", keep="last")   # D3
note(f"[D3] 原始運動場次(activities + manual,summaryId 去重): {len(s)}")
s["day"] = local_date(s.startTimeInSeconds, s.startTimeOffsetInSeconds)
s["dur_min"] = s.durationInSeconds / 60
s = s.rename(columns={"averageHeartRateInBeatsPerMinute": "avg_hr", "activeKilocalories": "kcal"})
s["type"] = s.activityType.replace({"TREADMILL_RUNNING": "RUNNING"})                 # D2
s = s[s.type.isin(TOP)]; note(f"[D1/D2] 只留前 5 類(跑步機併入跑步): {len(s)}")
n0 = len(s)
s = s[s.dur_min >= MIN_DUR];  note(f"[D13-1] 剔除時長 <{MIN_DUR} 分鐘: -{n0 - len(s)} -> {len(s)}"); n0 = len(s)
s = s[s.dur_min <= MAX_DUR];  note(f"[D13-2] 剔除時長 >{MAX_DUR} 分鐘: -{n0 - len(s)} -> {len(s)}"); n0 = len(s)
s = s[s.day >= DATA_START];   note(f"[D13-3] 剔除運動日早於 {DATA_START.date()}: -{n0 - len(s)} -> {len(s)}")

# D5 同人同天多場 -> 取最長一場,並標記場數與是否混合類型
g = s.groupby(["id", "day"])
s["n_sessions_day"] = g.id.transform("size")
s["mixed_day"] = (g.type.transform("nunique") > 1).astype(int)
s = s.sort_values("dur_min").groupby(["id", "day"], as_index=False).tail(1)
s = s[["id", "day", "type", "dur_min", "avg_hr", "kcal", "source", "n_sessions_day", "mixed_day"]]
note(f"[D5] 同人同天取最長一場 -> 人天: {len(s)}(其中同天多場 {int((s.n_sessions_day > 1).sum())},混合類型 {int(s.mixed_day.sum())})")

# ---------- 2. 隔天恢復指標與當天基準 ----------
d = rd("dailies.csv")
d["day"] = local_date(d.startTimeInSeconds, d.startTimeOffsetInSeconds)
d = d.sort_values("summaryId").drop_duplicates(["id", "day"], keep="last")           # D6
d = d[["id", "day", "restingHeartRateInBeatsPerMinute", "steps"]]
d.columns = ["id", "day", "rhr", "steps"]
n_rhr_hi = int((d.rhr > RHR_MAX).sum())
d.loc[d.rhr > RHR_MAX, "rhr"] = np.nan                                               # D13-4

sl = rd("sleeps.csv")
sl["day"] = pd.to_datetime(sl.calendarDate)                                          # D9 起床日
sl = sl.sort_values("summaryId").drop_duplicates(["id", "day"], keep="last")
sl["sleep_h"] = sl.durationInSeconds / 3600
sl["deep_pct"] = sl.deepSleepDurationInSeconds / sl.durationInSeconds
sl["stage_fail"] = ((sl.deepSleepDurationInSeconds == 0) & (sl.remSleepInSeconds == 0)).astype(int)   # D13-5
sl = sl[["id", "day", "sleep_h", "deep_pct", "stage_fail"]]

bb = rd("body_battery_values.csv", usecols=["id", "timestamp", "bodyBattery"])
bb["t"] = pd.to_datetime(bb.timestamp + TZ, unit="s")
bb["day"] = bb.t.dt.normalize()
bb = bb[bb.t.dt.hour < 12]                                                           # D7 中午前
bb = bb.groupby(["id", "day"], as_index=False).bodyBattery.max().rename(columns={"bodyBattery": "bb_morning"})

st = rd("stress_values.csv", usecols=["id", "timestamp", "stressLevel"])
st = st[st.stressLevel >= 0]                                                         # D8 排除 -1
st["day"] = pd.to_datetime(st.timestamp + TZ, unit="s").dt.normalize()
st = st.groupby(["id", "day"], as_index=False).stressLevel.mean().rename(columns={"stressLevel": "stress_mean"})

rec = (d.merge(sl, on=["id", "day"], how="outer")
        .merge(bb, on=["id", "day"], how="outer")
        .merge(st, on=["id", "day"], how="outer"))
rec["day"] = rec.day - pd.Timedelta(days=1)                                          # 對齊為運動當天
rec = rec.add_prefix("next_").rename(columns={"next_id": "id", "next_day": "day"})
base = d.rename(columns={"rhr": "today_rhr", "steps": "today_steps"})
today_st = st.rename(columns={"stress_mean": "today_stress"})
today_bb = bb.rename(columns={"bb_morning": "today_bb"})                             # D15 運動當天,定義同 D7

p = (s.merge(rec, on=["id", "day"], how="left")
      .merge(base, on=["id", "day"], how="left")
      .merge(today_st, on=["id", "day"], how="left")
      .merge(today_bb, on=["id", "day"], how="left"))

# D13-5 隔天睡眠分期失敗(只有淺睡,深睡與 REM 皆 0)整列剔除
n0 = len(p)
p = p[p.next_stage_fail.fillna(0) != 1].drop(columns="next_stage_fail")
note(f"[D13-5] 隔天睡眠分期失敗整列剔除: -{n0 - len(p)} -> {len(p)}")
note(f"[D13-4] 靜息心率 >{RHR_MAX} 設缺值(dailies 全表 {n_rhr_hi} 列);配對表內 next_rhr 缺值 {int(p.next_rhr.isna().sum())},today_rhr 缺值 {int(p.today_rhr.isna().sum())}")

p["weekday"] = p.day.dt.day_of_week
# 隔天是否也運動(依剔除後的運動人天)
nd = s[["id", "day"]].assign(day=lambda x: x.day - pd.Timedelta(days=1), next_exercise=1)
p = p.merge(nd, on=["id", "day"], how="left"); p["next_exercise"] = p.next_exercise.fillna(0).astype(int)

cols = ["id", "day", "type", "dur_min", "avg_hr", "kcal", "source", "n_sessions_day", "mixed_day",
        "next_rhr", "next_steps", "next_sleep_h", "next_deep_pct", "next_bb_morning", "next_stress_mean",
        "today_rhr", "today_steps", "today_stress", "today_bb", "weekday", "next_exercise"]
p = p[cols].sort_values(["day", "id"]).reset_index(drop=True)
p.to_csv(OUT / "pairs.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 摘要 ----------
Y = ["next_rhr", "next_bb_morning", "next_stress_mean", "next_deep_pct", "next_sleep_h"]
note("")
note(f"最終 pairs.csv: {len(p)} 人天,{p.id.nunique()} 人,日期 {p.day.min().date()} ~ {p.day.max().date()}")
gt = p.groupby("type")
t = pd.DataFrame({"人天": gt.size(), "人數": gt.id.nunique(),
                  "最多一人": gt.id.agg(lambda x: x.value_counts().iloc[0]),
                  "混合日": gt.mixed_day.sum()})
for y in Y: t[y.replace("next_", "") + "有值"] = gt[y].apply(lambda x: int(x.notna().sum()))
note(t.to_string())
note("")
note("各欄位缺值比例:\n" + p[Y + ["today_rhr", "today_steps", "today_stress", "today_bb"]].isna().mean().round(3).to_string())
note("")
note("描述統計:\n" + p[Y + ["dur_min", "avg_hr", "kcal"]].describe().T.round(2).to_string())
(OUT / "pairs_summary.txt").write_text("\n".join(log), encoding="utf-8")
