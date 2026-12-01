
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

D = Path("data")
if not D.exists():
    D = Path(__file__).resolve().parent.parent / "data"
env_raw = pd.read_csv(D / "env_raw_mapo_1101_1114.csv", dtype=str)
pop_raw = pd.read_csv(D / "pop_raw_mapo_1101_1114.csv", dtype=str)

DEPTH, TREES = 2, 100          # 모델 탭 설정과 같게
TARGET = "AVG_TP"

# ---------- 1. 데이터 ----------
print("== 1. 데이터 ==")
print(f"환경 원본 {len(env_raw):,}행, 센서 {env_raw['SN'].nunique()}개 / 유동인구 원본 {len(pop_raw):,}행")

# ---------- 환경 전처리 (온도만) ----------
e = env_raw.replace("", np.nan).copy()
e["time"] = pd.to_datetime(e["MSRMT_HR"].astype(str).str.replace("_", " "), errors="coerce")
e = e[e["time"].notna()]
dup = e.duplicated(["SN", "MSRMT_HR"], keep="first")
print(f"환경 중복: {dup.sum()}행")
e = e[~dup].copy()
e[TARGET] = pd.to_numeric(e[TARGET], errors="coerce")
bad = (e[TARGET] == -40) | (e[TARGET] < -30) | (e[TARGET] > 50)
print(f"온도 -40℃·범위 밖: {bad.sum()}개")
e.loc[bad, TARGET] = np.nan
e = e.sort_values(["SN", "time"])
med = (e.groupby("SN")[TARGET].rolling(5, center=True, min_periods=3).median()
        .reset_index(level=0, drop=True).reindex(e.index))
sp = (e[TARGET] - med).abs() > 5
print(f"온도 튀는 값: {sp.sum()}개")
e.loc[sp, TARGET] = np.nan
e["HOUR"] = e["time"].dt.floor("h")
env = e.groupby(["SN", "CGG", "DONG", "HOUR"], as_index=False)[TARGET].mean()

# ---------- 유동인구 전처리 ----------
p = pop_raw.replace("", np.nan).copy()
p["time"] = pd.to_datetime(p["SENSING_TIME"].astype(str).str.replace("_", " "), errors="coerce")
p = p[p["time"].notna()]
dup = p.duplicated(["SERIAL_NO", "SENSING_TIME"], keep="first")
p = p[~dup].copy()
p["VISITOR_COUNT"] = pd.to_numeric(p["VISITOR_COUNT"], errors="coerce")
p.loc[p["VISITOR_COUNT"] < 0, "VISITOR_COUNT"] = np.nan
print(f"방문자 0명: {(p['VISITOR_COUNT'] == 0).sum()}행 (README 1,578행과 대조)")
p["HOUR"] = p["time"].dt.floor("h")
p = p.rename(columns={"AUTONOMOUS_DISTRICT": "CGG", "ADMINISTRATIVE_DISTRICT": "DONG"})
pop = p.groupby(["SERIAL_NO", "CGG", "DONG", "HOUR"], as_index=False)["VISITOR_COUNT"].mean()

# ---------- 병합 ----------
pa = pop.groupby(["CGG", "DONG", "HOUR"], as_index=False)["VISITOR_COUNT"].mean() \
        .rename(columns={"VISITOR_COUNT": "VISITOR_MEAN"})
ea = env.groupby(["CGG", "DONG", "HOUR"], as_index=False)[TARGET].mean()
merged = pd.merge(pa, ea, on=["CGG", "DONG", "HOUR"], how="inner")
final = merged.dropna(subset=["VISITOR_MEAN"])
print(f"병합 후 {len(merged):,}행, 분석 행 {len(final):,}행 (README 1,008행과 대조)")

# ---------- 모델 준비 (앱과 같은 옵션: sin/cos, 원-핫, 주말, 날씨 제거) ----------
def prepare(df, detr=True):
    d = df.dropna(subset=[TARGET]).sort_values("HOUR").copy()
    d["시각"] = d["HOUR"].dt.hour
    d["요일"] = d["HOUR"].dt.dayofweek
    d["날짜"] = d["HOUR"].dt.date
    d["_y"] = d[TARGET] - d.groupby("날짜")[TARGET].transform("mean") if detr else d[TARGET]
    d["시각_sin"] = np.sin(2 * np.pi * d["시각"] / 24)
    d["시각_cos"] = np.cos(2 * np.pi * d["시각"] / 24)
    oh = [f"시각_{h:02d}시" for h in range(24)]
    for h in range(24):
        d[oh[h]] = (d["시각"] == h).astype(int)
    d["주말"] = (d["요일"] >= 5).astype(int)
    tf = ["요일", "시각_sin", "시각_cos"] + oh + ["주말"]
    return d, tf

def models():
    return {
        "선형 회귀": LinearRegression(),
        "결정 트리": DecisionTreeRegressor(max_depth=DEPTH, min_samples_leaf=10, random_state=0),
        "랜덤 포레스트": RandomForestRegressor(n_estimators=TREES, max_depth=DEPTH,
                                          min_samples_leaf=10, n_jobs=-1, random_state=0),
        "그래디언트 부스팅": HistGradientBoostingRegressor(max_depth=DEPTH, max_iter=TREES,
                                                   learning_rate=0.1, random_state=0),
    }

def mets(yt, yp):
    return mean_absolute_error(yt, yp), np.sqrt(mean_squared_error(yt, yp)), r2_score(yt, yp)

d, tf = prepare(final, detr=True)
times = np.sort(d["HOUR"].unique())
cut = times[max(1, min(len(times) - 1, int(len(times) * 80 / 100)))]
tr, te = d[d["HOUR"] < cut], d[d["HOUR"] >= cut]
print(f"\n== 2. 분할 == 학습 {len(tr)}행, 테스트 {len(te)}행 (README 804/204와 대조)")
ytr, yte = tr["_y"], te["_y"]

print("\n== 3. 기준선 ==")
b1 = np.full(len(yte), ytr.mean())
hb = te["시각"].map(tr.groupby("시각")["_y"].mean()).fillna(ytr.mean()).values
m1, m2 = mets(yte, b1), mets(yte, hb)
print(f"평균 예측 MAE {m1[0]:.3f}, RMSE {m1[1]:.3f}, R² {m1[2]:.3f}")
print(f"시각별 평균 MAE {m2[0]:.3f}, RMSE {m2[1]:.3f}, R² {m2[2]:.3f}")

print("\n== 4. 후보 모델 (입력 C: 시각·요일+방문자 수) ==")
C = tf + ["VISITOR_MEAN"]
mae_C = {}
for name, m in models().items():
    m.fit(tr[C], ytr)
    r = mets(yte, m.predict(te[C]))
    mae_C[name] = r[0]
    print(f"{name}: MAE {r[0]:.3f}, RMSE {r[1]:.3f}, R² {r[2]:.3f}, "
          f"평균 예측 대비 {(m1[0]-r[0])/m1[0]*100:.1f}%")
best = min(mae_C, key=mae_C.get)
print(f"MAE 최저: {best} ({mae_C[best]:.3f}), 시각별 평균 대비 {(m2[0]-mae_C[best])/m2[0]*100:.1f}% 감소")

print("\n== 5. 방문자 수 효과 (B → C) ==")
for name, m in models().items():
    m.fit(tr[tf], ytr)
    mb = mean_absolute_error(yte, m.predict(te[tf]))
    print(f"{name}: B {mb:.3f} → C {mae_C[name]:.3f}, MAE 감소 {(mb-mae_C[name])/mb*100:+.1f}%")

print("\n== 6. 시간 순서 교차검증 (4분할) ==")
dd = d.reset_index(drop=True)
for label, cols in [("C", C), ("B", tf)]:
    for name, m in models().items():
        maes = []
        for a, b in TimeSeriesSplit(n_splits=4).split(dd):
            m.fit(dd.loc[a, cols], dd.loc[a, "_y"])
            maes.append(mean_absolute_error(dd.loc[b, "_y"], m.predict(dd.loc[b, cols])))
        print(f"[{label}] {name}: 평균 {np.mean(maes):.3f}, 표준편차 {np.std(maes):.3f}, "
              f"{min(maes):.3f}~{max(maes):.3f}")

print("\n== 7. 날씨 효과 제거 끄기 (참고) ==")
d0, tf0 = prepare(final, detr=False)
t0, s0 = d0[d0["HOUR"] < cut], d0[d0["HOUR"] >= cut]
lr = LinearRegression().fit(t0[tf0 + ["VISITOR_MEAN"]], t0["_y"])
print(f"선형 회귀 R²(제거 안 함): {r2_score(s0['_y'], lr.predict(s0[tf0 + ['VISITOR_MEAN']])):.3f}")
