import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

st.set_page_config(page_title="인파기상청", page_icon="🌡️", layout="wide")

# ---------------- API 키 (Streamlit Secrets) ----------------
try:
    ENV_KEY = st.secrets["ENV_API_KEY"]
    POP_KEY = st.secrets["POP_API_KEY"]
except KeyError as e:
    st.error(f"필수 API 키가 없습니다: {e}")
    st.stop()

ENV_SERVICE, POP_SERVICE, PAGE = "IotVdata017", "IotVdata018", 1000
MAX_DAYS = 14
ALWAYS = ["AVG_TP", "AVG_HUM"]   # 값이 적어도 항상 분석에 포함

DISTRICTS = {
    "강남구": "Gangnam-gu", "강동구": "Gangdong-gu", "강북구": "Gangbuk-gu",
    "강서구": "Gangseo-gu", "관악구": "Gwanak-gu", "광진구": "Gwangjin-gu",
    "구로구": "Guro-gu", "금천구": "Geumcheon-gu", "노원구": "Nowon-gu",
    "도봉구": "Dobong-gu", "동대문구": "Dongdaemun-gu", "동작구": "Dongjak-gu",
    "마포구": "Mapo-gu", "서대문구": "Seodaemun-gu", "서초구": "Seocho-gu",
    "성동구": "Seongdong-gu", "성북구": "Seongbuk-gu", "송파구": "Songpa-gu",
    "양천구": "Yangcheon-gu", "영등포구": "Yeongdeungpo-gu", "용산구": "Yongsan-gu",
    "은평구": "Eunpyeong-gu", "종로구": "Jongno-gu", "중구": "Jung-gu",
    "중랑구": "Jungnang-gu",
}

# 후보 환경 열 (소음은 선생님 의견에 따라 제외)
CANDS = {
    "AVG_TP": "온도(℃)", "AVG_HUM": "습도(%)", "AVG_WSPD": "풍속(m/s)",
    "AVG_INILLU": "조도(lux)", "AVG_UV": "자외선(UV)",
    "AVG_VIBR_XCRD": "진동 x(g)", "AVG_VIBR_YCRD": "진동 y(g)", "AVG_VIBR_ZCRD": "진동 z(g)",
    "AVG_GT": "흑구온도(℃)", "AVG_NTDX": "이산화질소(ppm)", "AVG_CBMX": "일산화탄소(ppm)",
    "AVG_SO": "이산화황(ppm)", "AVG_NH3": "암모니아(ppm)", "AVG_H2S": "황화수소(ppm)",
    "AVG_OZON": "오존(ppm)",
}
VIBR = ["AVG_VIBR_XCRD", "AVG_VIBR_YCRD", "AVG_VIBR_ZCRD"]
KO = {
    "MDL_NO": "모델번호", "SN": "시리얼(환경)", "MSRMT_HR": "측정시간", "RGN": "지역유형",
    "CGG": "자치구", "DONG": "행정동", "MODEL_NM": "모델명", "SERIAL_NO": "시리얼(유동인구)",
    "SENSING_TIME": "측정시간", "REGION": "지역유형", "AUTONOMOUS_DISTRICT": "자치구",
    "ADMINISTRATIVE_DISTRICT": "행정동", "VISITOR_COUNT": "방문자 수(명)",
    "REG_DTTM": "등록일시", "REG_DT": "등록일시", "HOUR": "시간(1시간 단위)",
    "VISITOR_MEAN": "평균 방문자 수(명)", **CANDS,
}


def ko(df):
    return df.rename(columns=KO)


def show(df, n=1000):
    if len(df) > n:
        st.caption(f"전체 {len(df):,}행 중 앞 {n:,}행만 표시합니다.")
    st.dataframe(df.head(n), use_container_width=True, hide_index=True)


def safe_table(df):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype(str)
    st.dataframe(d, use_container_width=True, hide_index=True)


# ---------------- API (페이지 단위 병렬) ----------------
_session = requests.Session()


@st.cache_data(ttl=600, show_spinner=False)
def fetch_page(key, service, gu, day, start, end):
    url = f"http://openapi.seoul.go.kr:8088/{key}/json/{service}/{start}/{end}/"
    if gu and day:
        url += f"{gu}/{day}"
    try:
        j = _session.get(url, timeout=20).json()
    except Exception:
        raise RuntimeError(f"{service} 호출 실패(네트워크 또는 응답 형식 오류)")  # 키 노출 방지
    if service not in j:
        res = j.get("RESULT", {})
        if res.get("CODE") == "INFO-200":
            return 0, []
        raise RuntimeError(f"{service}: {res.get('MESSAGE', '알 수 없는 오류')}")
    block = j[service]
    return int(block.get("list_total_count", 0)), block.get("row", [])


def fetch_safe(key, service, gu, day, start, end):
    try:
        return fetch_page(key, service, gu, day, start, end)
    except RuntimeError:
        return 0, []


def fetch_all(key, service, gu, days, max_pages):
    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        firsts = list(ex.map(lambda d: (d, fetch_safe(key, service, gu, d, 1, PAGE)), days))
    todo = []
    for d, (total, r) in firsts:
        rows += r
        last = min((total + PAGE - 1) // PAGE, max_pages)
        for pg in range(2, last + 1):
            todo.append((d, (pg - 1) * PAGE + 1, pg * PAGE))
    if todo:
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(fetch_safe, key, service, gu, d, s, e) for d, s, e in todo]
            for f in futs:
                rows += f.result()[1]
    return pd.DataFrame(rows)


# ---------------- 전처리: 환경정보 ----------------
@st.cache_data(show_spinner="환경정보 전처리 중...")
def clean_env(raw, hum100_missing, min_cover, thr):
    """thr: {'illu': 기준 or None, 'vibr': 기준 or None, 'uv': 기준 or None}"""
    steps, n_raw = [], len(raw)

    def add(stage, col, rule, action, n_val, n_sn):
        steps.append({"단계": stage, "대상": col, "기준": rule, "처리": action,
                      "해당 값 수": int(n_val), "관련 센서 수": str(n_sn)})

    df = raw.replace("", np.nan).copy()
    for c in CANDS:
        if c not in df.columns:
            df[c] = np.nan

    df["time"] = pd.to_datetime(df["MSRMT_HR"].astype(str).str.replace("_", " "), errors="coerce")
    bad_t = df["time"].isna()
    add("1. 시간", "측정시간", "날짜로 해석 불가", "행 제외", bad_t.sum(), df.loc[bad_t, "SN"].nunique())
    df = df[~bad_t]

    dup = df.duplicated(["SN", "MSRMT_HR"], keep="first")
    add("2. 중복", "시리얼+측정시간", "같은 센서·같은 시각이 2번 이상", "첫 행만 유지", dup.sum(), df.loc[dup, "SN"].nunique())
    df = df[~dup].copy()
    n_after_dup = len(df)

    for c in CANDS:
        before = df[c].notna().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        n = before - df[c].notna().sum()
        if n:
            add("3. 형식", CANDS[c], "숫자로 변환 불가", "빈 값 처리", n, "-")

    cover_raw = {c: df[c].notna().mean() * 100 for c in CANDS}

    # 4) 사용자 기준 이하 값 결측 처리 (조도·진동·자외선)
    if thr.get("illu") is not None:
        m = df["AVG_INILLU"] <= thr["illu"]
        add("4. 사용자 기준", "조도", f"값 ≤ {thr['illu']} lux", "결측 처리", m.sum(), df.loc[m, "SN"].nunique())
        df.loc[m, "AVG_INILLU"] = np.nan
    if thr.get("uv") is not None:
        m = df["AVG_UV"] <= thr["uv"]
        add("4. 사용자 기준", "자외선", f"값 ≤ {thr['uv']}", "결측 처리", m.sum(), df.loc[m, "SN"].nunique())
        df.loc[m, "AVG_UV"] = np.nan
    if thr.get("vibr") is not None:
        for c in VIBR:
            m = df[c].abs() <= thr["vibr"]
            add("4. 사용자 기준", CANDS[c], f"|값| ≤ {thr['vibr']} g", "결측 처리", m.sum(), df.loc[m, "SN"].nunique())
            df.loc[m, c] = np.nan

    # 5) 열별 값 보유 비율 -> 분석 열 선택
    cover = {c: df[c].notna().mean() * 100 for c in CANDS}
    metrics = [c for c in CANDS if c in ALWAYS or cover[c] >= min_cover]
    for c in CANDS:
        if c in metrics:
            used = "분석에 사용(고정)" if c in ALWAYS else "분석에 사용"
        else:
            used = f"값이 {min_cover:g}% 미만이라 제외"
        add("5. 결측", CANDS[c], f"값이 있는 비율 {cover[c]:.1f}%", used,
            df[c].isna().sum(), df.loc[df[c].isna(), "SN"].nunique())
    miss0 = {c: int(df[c].isna().sum()) for c in metrics}

    # 6) 범위 이상치
    if "AVG_TP" in metrics:
        bad = (df["AVG_TP"] == -40) | (df["AVG_TP"] < -30) | (df["AVG_TP"] > 50)
        add("6. 이상치(범위)", "온도", "-40℃(센서 오류 기본값) 또는 -30℃ 미만·50℃ 초과", "빈 값 처리", bad.sum(), df.loc[bad, "SN"].nunique())
        df.loc[bad, "AVG_TP"] = np.nan
    if "AVG_HUM" in metrics:
        bad = (df["AVG_HUM"] < 0) | (df["AVG_HUM"] > 100)
        add("6. 이상치(범위)", "습도", "0% 미만 또는 100% 초과", "빈 값 처리", bad.sum(), df.loc[bad, "SN"].nunique())
        df.loc[bad, "AVG_HUM"] = np.nan
    for c in metrics:
        if c in ("AVG_TP", "AVG_HUM", "AVG_GT") or c in VIBR:   # 진동은 음수도 정상값
            continue
        bad = df[c] < 0
        add("6. 이상치(범위)", CANDS[c], "음수(물리적으로 불가능)", "빈 값 처리", bad.sum(), df.loc[bad, "SN"].nunique())
        df.loc[bad, c] = np.nan

    # 7) 의심 값
    if "AVG_HUM" in metrics:
        m = df["AVG_HUM"] == 100
        add("7. 의심 값", "습도", "정확히 100%", "결측 처리" if hum100_missing else "유지(분석에 사용)", m.sum(), df.loc[m, "SN"].nunique())
        if hum100_missing:
            df.loc[m, "AVG_HUM"] = np.nan

    # 8) 온도 튀는 값
    if "AVG_TP" in metrics:
        df = df.sort_values(["SN", "time"])
        med = (df.groupby("SN")["AVG_TP"].rolling(5, center=True, min_periods=3).median()
                 .reset_index(level=0, drop=True).reindex(df.index))
        sp = (df["AVG_TP"] - med).abs() > 5
        add("8. 이상치(튐)", "온도", "같은 센서 앞뒤 5개 중앙값과 5℃ 초과 차이", "빈 값 처리", sp.sum(), df.loc[sp, "SN"].nunique())
        df.loc[sp, "AVG_TP"] = np.nan

    miss1 = {c: int(df[c].isna().sum()) for c in metrics}

    # 9) 센서별 1시간 평균
    df["HOUR"] = df["time"].dt.floor("h")
    agg = df.groupby(["SN", "CGG", "DONG", "HOUR"], as_index=False)[metrics].mean()
    add("9. 집계", "전체", "센서별 1시간 평균(두 데이터의 측정 분이 다름)", f"{len(df):,}행 → {len(agg):,}행", len(df), df["SN"].nunique())

    sensors = (df.groupby("SN")[metrics].apply(lambda x: x.notna().mean() * 100).round(1)
                 .rename(columns=CANDS).reset_index().rename(columns={"SN": "센서(환경)"}))
    stat = {"n_raw": n_raw, "n_dedup": n_after_dup, "n_agg": len(agg),
            "miss0": miss0, "miss1": miss1, "metrics": metrics,
            "cover": cover, "cover_raw": cover_raw}
    return agg, pd.DataFrame(steps), sensors, stat


# ---------------- 전처리: 유동인구 ----------------
@st.cache_data(show_spinner="유동인구 전처리 중...")
def clean_pop(raw):
    steps = []
    df = raw.replace("", np.nan).copy()
    df["time"] = pd.to_datetime(df["SENSING_TIME"].astype(str).str.replace("_", " "), errors="coerce")
    bad_t = df["time"].isna()
    steps.append(("시간 해석 불가", "행 제외", int(bad_t.sum())))
    df = df[~bad_t]
    dup = df.duplicated(["SERIAL_NO", "SENSING_TIME"], keep="first")
    steps.append(("같은 센서·같은 시각 중복", "첫 행만 유지", int(dup.sum())))
    df = df[~dup].copy()
    df["VISITOR_COUNT"] = pd.to_numeric(df["VISITOR_COUNT"], errors="coerce")
    steps.append(("방문자 수 빈 값/숫자 아님", "그대로 빈 값", int(df["VISITOR_COUNT"].isna().sum())))
    neg = df["VISITOR_COUNT"] < 0
    steps.append(("방문자 수 음수", "빈 값 처리", int(neg.sum())))
    df.loc[neg, "VISITOR_COUNT"] = np.nan
    steps.append(("방문자 수 0명", "실제 값이라 유지(비율 확인용)", int((df["VISITOR_COUNT"] == 0).sum())))
    q999 = df["VISITOR_COUNT"].quantile(0.999)
    hi = df["VISITOR_COUNT"] > q999
    steps.append((f"방문자 수 상위 0.1%(>{q999:.0f}명)", "실제 인파일 수 있어 유지(확인만)", int(hi.sum())))
    df["HOUR"] = df["time"].dt.floor("h")
    df = df.rename(columns={"AUTONOMOUS_DISTRICT": "CGG", "ADMINISTRATIVE_DISTRICT": "DONG"})
    agg = (df.groupby(["SERIAL_NO", "CGG", "DONG", "HOUR"], as_index=False)["VISITOR_COUNT"]
             .mean().rename(columns={"VISITOR_COUNT": "VISITOR_MEAN"}))
    steps.append(("센서별 1시간 평균 집계", f"{len(df):,}행 → {len(agg):,}행", len(df)))
    return agg, pd.DataFrame(steps, columns=["처리 대상", "처리", "해당 행 수"])


def overview(df):
    d = df.replace("", np.nan)
    return pd.DataFrame({"열 이름": [KO.get(c, c) for c in d.columns],
                         "자료형": [str(t) for t in d.dtypes],
                         "빈 값 개수": d.isna().sum().values,
                         "빈 값 비율(%)": (d.isna().mean() * 100).round(1).values})


# ---------------- 사이드바 ----------------
st.title("🚶 인파기상청")
st.caption("유동인구가 밀집하면 그 지역의 환경 수치는 정말 변하는가")

with st.sidebar:
    st.header("⚙️ 조회 조건")
    ko_gu = st.selectbox("자치구", list(DISTRICTS), index=list(DISTRICTS).index("마포구"))
    today = pd.Timestamp.today().date()
    rng = st.date_input("날짜 범위 (시작일 ~ 종료일)",
                        value=(today - pd.Timedelta(days=3), today - pd.Timedelta(days=1)),
                        min_value=today - pd.Timedelta(days=31), max_value=today)
    st.caption(f"Open API는 최근 한 달 자료만 제공합니다. 최대 {MAX_DAYS}일까지 조회.")
    btn = st.button("📥 API에서 데이터 불러오기", type="primary")

    st.header("🧹 결측 처리 기준(팀 결정)")
    hum100_missing = st.checkbox("습도 100%를 결측으로 처리", value=False)
    min_cover = st.slider("열 사용 최소 값 비율(%)", 0.0, 30.0, 5.0, 0.5,
                          help="값이 있는 비율이 이보다 낮은 열은 분석에서 뺍니다. 가스 열이 안 보이면 낮춰 보세요.")
    st.markdown("**낮은 값을 결측으로 처리**")
    thr = {"illu": None, "vibr": None, "uv": None}
    if st.checkbox("조도: 이 값 이하를 결측", value=False):
        thr["illu"] = st.number_input("조도 기준 (lux 이하)", min_value=0.0, value=0.0, step=1.0)
    if st.checkbox("진동: |값|이 이 값 이하면 결측", value=False):
        thr["vibr"] = st.number_input("진동 기준 (g 이하, 절댓값)", min_value=0.0, value=0.0, step=0.001, format="%.4f")
    if st.checkbox("자외선: 이 값 이하를 결측", value=False):
        thr["uv"] = st.number_input("자외선 기준 (UV 이하)", min_value=0.0, value=0.0, step=0.1)
    st.caption("조도는 밤에 실제로 0에 가깝습니다. 기준을 올릴수록 밤 데이터가 사라지니 전후를 비교해 log에 기록하세요. "
               "온도 -40℃는 항상 결측 처리합니다.")

if btn:
    if not (isinstance(rng, (tuple, list)) and len(rng) == 2):
        st.sidebar.error("달력에서 시작일과 종료일을 모두 선택하세요.")
        st.stop()
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(rng[0], rng[1])]
    if len(days) > MAX_DAYS:
        st.sidebar.error(f"{MAX_DAYS}일 이하로 선택하세요. (현재 {len(days)}일)")
        st.stop()
    gu, notice = DISTRICTS[ko_gu], ""
    try:
        bar = st.progress(0, text="환경정보 불러오는 중...")
        env_raw = fetch_all(ENV_KEY, ENV_SERVICE, gu, days, 5)
        bar.progress(50, text="유동인구 불러오는 중...")
        pop_raw = fetch_all(POP_KEY, POP_SERVICE, gu, days, 5)
        if pop_raw.empty:
            bar.progress(80, text="유동인구 서버 필터가 안 되어 최신 데이터에서 고르는 중...")
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(fetch_safe, POP_KEY, POP_SERVICE, None, None,
                                  (i - 1) * PAGE + 1, i * PAGE) for i in range(1, 7)]
                latest = pd.DataFrame([r for f in futs for r in f.result()[1]])
            if not latest.empty:
                pop_raw = latest[(latest["AUTONOMOUS_DISTRICT"] == gu) &
                                 (latest["SENSING_TIME"].str[:10].isin(days))]
            notice = "유동인구는 서버 필터가 적용되지 않아 최신 데이터에서 골랐습니다."
        bar.progress(100, text="완료")
        bar.empty()
        st.session_state.update(env_raw=env_raw, pop_raw=pop_raw, notice=notice,
                                cond=(ko_gu, days[0], days[-1], len(days)))
    except Exception as e:
        st.error(f"API 오류: {e}")
        st.stop()

if "env_raw" not in st.session_state:
    st.info("왼쪽에서 자치구와 날짜 범위를 고르고 **데이터 불러오기**를 눌러주세요.")
    st.stop()

env_raw, pop_raw = st.session_state["env_raw"], st.session_state["pop_raw"]
gu_name, d0, d1, n_days = st.session_state["cond"]
if st.session_state["notice"]:
    st.warning(st.session_state["notice"])
if env_raw.empty or pop_raw.empty:
    st.error("한쪽 데이터가 비어 있습니다. 다른 날짜나 자치구를 골라보세요.")
    st.stop()

env, env_log, env_sensor, es = clean_env(env_raw, hum100_missing, float(min_cover), thr)
pop, pop_log = clean_pop(pop_raw)
METRICS = {c: CANDS[c] for c in es["metrics"]}

# ---------------- 병합 (자치구 + 행정동 + 1시간) ----------------
pa = pop.groupby(["CGG", "DONG", "HOUR"], as_index=False)["VISITOR_MEAN"].mean()
ea = env.groupby(["CGG", "DONG", "HOUR"], as_index=False)[list(METRICS)].mean()
merged = pd.merge(pa, ea, on=["CGG", "DONG", "HOUR"], how="inner")
final = merged.dropna(subset=["VISITOR_MEAN"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("조회 조건", gu_name)
c2.metric("기간", f"{d0} ~ {d1}", f"{n_days}일", delta_color="off")
c3.metric("환경정보 원본", f"{len(env_raw):,}행")
c4.metric("유동인구 원본", f"{len(pop_raw):,}행")

tab_ov, tab_clean, tab_merge, tab_graph, tab_model, tab_all, tab_raw = st.tabs(
    ["📋 데이터 개요", "🧹 결측치·이상치 처리", "🔗 병합 기록", "📈 그래프와 발견",
     "🤖 모델 비교", "🏆 종합 평가(모든 환경 값)", "🗂 데이터 보기"])

with tab_ov:
    st.subheader("환경정보 (IotVdata017)")
    st.write(f"**{len(env_raw):,}행 × {env_raw.shape[1]}열**")
    safe_table(overview(env_raw))
    st.subheader("유동인구 (IotVdata018)")
    st.write(f"**{len(pop_raw):,}행 × {pop_raw.shape[1]}열**")
    safe_table(overview(pop_raw))
    st.caption("API가 빈 값을 빈 문자열로 주므로 빈 값으로 바꿔 센 결과입니다. 자료형은 API 원본 그대로(object=문자열)입니다.")

with tab_clean:
    st.subheader("분석에 쓸 환경 열 선택 결과")
    safe_table(pd.DataFrame({
        "열": [CANDS[c] for c in CANDS],
        "원본 값 비율(%)": [round(es["cover_raw"][c], 1) for c in CANDS],
        "사용자 기준 적용 후 값 비율(%)": [round(es["cover"][c], 1) for c in CANDS],
        "사용 여부": ["사용" if c in METRICS else "제외(값 부족)" for c in CANDS]}))
    st.caption(f"값이 있는 비율이 {min_cover:g}% 미만인 열은 분석에서 뺍니다(온도·습도는 항상 사용). "
               "가스·풍속 열이 '제외'라면 API가 그 열을 거의 채우지 않은 것입니다. 사이드바 슬라이더로 기준을 낮춰 확인할 수 있습니다. "
               "소음은 방문자 수가 소음을 올리는 방향의 관계라(선생님 의견) 제외했습니다.")
    st.subheader("환경정보 처리 단계")
    safe_table(env_log)
    st.subheader("분석 열별 빈 값 변화 (센서별 10분 단위 행 기준)")
    safe_table(pd.DataFrame({
        "열": list(METRICS.values()),
        "처리 전 빈 값": [es["miss0"][c] for c in METRICS],
        "처리 후 빈 값": [es["miss1"][c] for c in METRICS],
        "새로 빈 값이 된 수(이상치)": [es["miss1"][c] - es["miss0"][c] for c in METRICS],
        "처리 후 빈 값 비율(%)": [round(es["miss1"][c] / max(es["n_dedup"], 1) * 100, 1) for c in METRICS]}))
    st.subheader("센서별 값이 있는 비율(%)")
    safe_table(env_sensor.head(60))
    st.subheader("유동인구 처리 단계")
    safe_table(pop_log)
    st.subheader("처리 전후 행 수")
    safe_table(pd.DataFrame({
        "단계": ["환경정보 원본", "중복·시간오류 제거 후", "센서별 1시간 집계 후",
                "유동인구 원본", "유동인구 센서별 1시간 집계 후",
                "병합 후(행정동×시간)", "분석에 쓰는 행(방문자 수 있음)"],
        "행 수": [es["n_raw"], es["n_dedup"], es["n_agg"], len(pop_raw), len(pop), len(merged), len(final)]}))

with tab_merge:
    st.write("**병합 방식:** 자치구 + 행정동 + 1시간 단위 (두 API의 센서 번호 체계가 달라 센서 대응표 없이 병합)")
    st.write(f"병합 전: 환경 {len(env):,}행 · 유동인구 {len(pop):,}행 → 행정동 단위 집계: 환경 {len(ea):,}행 · 유동인구 {len(pa):,}행 "
             f"→ 병합 후 {len(merged):,}행")
    st.write(f"환경 센서 {env['SN'].nunique()}개 · 유동인구 센서 {pop['SERIAL_NO'].nunique()}개 · "
             f"행정동 {merged['DONG'].nunique()}개")
    per_dong = pd.DataFrame({"행정동": sorted(set(env["DONG"]) | set(pop["DONG"]))})
    per_dong["환경 센서 수"] = per_dong["행정동"].map(env.groupby("DONG")["SN"].nunique()).fillna(0).astype(int)
    per_dong["유동인구 센서 수"] = per_dong["행정동"].map(pop.groupby("DONG")["SERIAL_NO"].nunique()).fillna(0).astype(int)
    safe_table(per_dong)
    st.caption("한 행정동에 센서가 여러 개면 평균으로 섞입니다(한계).")

# ---------------- 그래프 ----------------
with tab_graph:
    if not METRICS or len(final) < 5:
        st.info("분석에 쓸 수 있는 행이 5개 미만입니다. 기간을 넓히거나 다른 자치구를 골라보세요.")
    else:
        st.caption(f"{gu_name} · {d0} ~ {d1} · 병합 행 {len(final):,}개")
        left, right = st.columns(2)
        y = left.selectbox("볼 환경 지표", list(METRICS), format_func=METRICS.get)
        drop0 = right.checkbox("방문자 0명인 행 제외", value=False)

        p_all = final.dropna(subset=[y]).copy()
        p_all["시각"] = p_all["HOUR"].dt.hour
        p = p_all[p_all["VISITOR_MEAN"] > 0].copy() if drop0 else p_all
        if len(p) < 5:
            st.info("조건에 맞는 행이 5개 미만입니다.")
        else:
            zero_share = (p_all["VISITOR_MEAN"] == 0).mean() * 100
            z = p_all.groupby("시각")["VISITOR_MEAN"].apply(lambda s: (s == 0).mean() * 100).reset_index(name="0명 비율")
            st.markdown(f"방문자 평균이 **0명인 행: {zero_share:.1f}%** ({int((p_all['VISITOR_MEAN']==0).sum()):,} / {len(p_all):,}행)")

            x = p["VISITOR_MEAN"]
            r = x.corr(p[y])
            slope, icpt = np.polyfit(x, p[y], 1)
            xd = x - p.groupby("시각")["VISITOR_MEAN"].transform("mean")
            yd = p[y] - p.groupby("시각")[y].transform("mean")
            r_in = xd.corr(yd)
            slope_in = np.polyfit(xd, yd, 1)[0] if xd.std() > 0 else np.nan

            fig1 = px.scatter(p, x="VISITOR_MEAN", y=y, opacity=0.5,
                              labels={"VISITOR_MEAN": "평균 방문자 수 (명)", y: METRICS[y]},
                              title=f"그래프 1. 방문자 수와 {METRICS[y]}의 관계")
            xs = np.array([x.min(), x.max()])
            fig1.add_trace(go.Scatter(x=xs, y=slope * xs + icpt, mode="lines", name="추세선", line=dict(color="red")))
            st.plotly_chart(fig1, use_container_width=True)
            st.markdown(f"**찾아낸 것:** 방문자 수와 {METRICS[y]}의 상관계수는 **{r:.3f}**, 방문자 10명 증가당 **{slope*10:+.3f}**. "
                        f"같은 시각끼리만 비교하면(시각별 평균을 뺀 값) 상관계수 **{r_in:.3f}**, 10명당 **{slope_in*10:+.3f}**입니다. (n={len(p):,})")

            hh = p.groupby("시각")[["VISITOR_MEAN", y]].mean().reset_index()
            fig2 = make_subplots(specs=[[{"secondary_y": True}]])
            fig2.add_trace(go.Scatter(x=hh["시각"], y=hh["VISITOR_MEAN"], name="평균 방문자 수(명)", mode="lines+markers"), secondary_y=False)
            fig2.add_trace(go.Scatter(x=hh["시각"], y=hh[y], name=f"평균 {METRICS[y]}", mode="lines+markers"), secondary_y=True)
            fig2.update_layout(title=f"그래프 2. 하루 중 시각별 방문자 수와 {METRICS[y]}")
            fig2.update_xaxes(title_text="하루 중 시각 (시)", dtick=2)
            fig2.update_yaxes(title_text="평균 방문자 수 (명)", secondary_y=False)
            fig2.update_yaxes(title_text=f"평균 {METRICS[y]}", secondary_y=True)
            st.plotly_chart(fig2, use_container_width=True)
            pk_v, pk_y = hh.loc[hh["VISITOR_MEAN"].idxmax()], hh.loc[hh[y].idxmax()]
            st.markdown(f"**찾아낸 것:** 방문자 수는 **{int(pk_v['시각'])}시**({pk_v['VISITOR_MEAN']:.1f}명), "
                        f"{METRICS[y]}은 **{int(pk_y['시각'])}시**({pk_y[y]:.2f})에 가장 높습니다. "
                        f"시각별 평균끼리의 상관계수는 **{hh['VISITOR_MEAN'].corr(hh[y]):.3f}**입니다.")

            q = p.copy()
            q["구간"] = pd.qcut(q["VISITOR_MEAN"].rank(method="first"), 4,
                               labels=["적음(하위25%)", "보통 이하", "보통 이상", "많음(상위25%)"])
            fig3 = px.box(q, x="구간", y=y, labels={"구간": "방문자 수 구간", y: METRICS[y]},
                          title=f"그래프 3. 방문자 수 구간별 {METRICS[y]} 분포")
            st.plotly_chart(fig3, use_container_width=True)
            m = q.groupby("구간", observed=True)[y].mean()
            st.markdown(f"**찾아낸 것:** 방문자가 가장 적은 구간의 {METRICS[y]} 평균은 **{m.iloc[0]:.2f}**, "
                        f"가장 많은 구간은 **{m.iloc[-1]:.2f}** (차이 {m.iloc[-1]-m.iloc[0]:+.2f}).")

            fig4 = px.bar(z, x="시각", y="0명 비율",
                          labels={"시각": "하루 중 시각 (시)", "0명 비율": "방문자 0명인 행의 비율 (%)"},
                          title="그래프 4. 시각별 방문자 0명 비율")
            st.plotly_chart(fig4, use_container_width=True)
            zmax = z.loc[z["0명 비율"].idxmax()]
            zmin = z.loc[z["0명 비율"].idxmin()]
            st.markdown(f"**찾아낸 것:** 0명 비율은 **{int(zmax['시각'])}시**에 {zmax['0명 비율']:.1f}%로 가장 높고, "
                        f"**{int(zmin['시각'])}시**에 {zmin['0명 비율']:.1f}%로 가장 낮습니다.")


# ---------------- 모델 비교 ----------------
def make_models(depth, trees):
    return {
        "선형 회귀": LinearRegression(),
        "결정 트리": DecisionTreeRegressor(max_depth=depth, min_samples_leaf=10, random_state=0),
        "랜덤 포레스트": RandomForestRegressor(n_estimators=trees, max_depth=depth,
                                          min_samples_leaf=10, n_jobs=-1, random_state=0),
        "그래디언트 부스팅": HistGradientBoostingRegressor(max_depth=depth, max_iter=trees,
                                                   learning_rate=0.1, random_state=0),
    }


def metrics_of(yt, yp):
    return (mean_absolute_error(yt, yp), np.sqrt(mean_squared_error(yt, yp)), r2_score(yt, yp))


with tab_model:
    st.subheader("모델 비교: 방문자 수가 환경 수치를 얼마나 더 설명하는가")
    st.markdown("정답(y)은 환경 값, 입력(X)은 방문자 수와 시간 정보입니다. "
                "시간 순서로 나눠(앞쪽 학습, 뒤쪽 테스트) 평가합니다.")

    if not METRICS or len(final) < 50:
        st.info("모델을 만들기엔 행이 부족합니다(50행 미만). 기간을 넓혀 보세요.")
    else:
        # ---- 설정 ----
        with st.container(border=True):
            st.markdown("**① 기본 설정**")
            c1_, c2_, c3_, c4_ = st.columns(4)
            target = c1_.selectbox("예측할 환경 값", list(METRICS), format_func=METRICS.get, key="m_target")
            feat_set = c2_.selectbox("입력 세트", ["A. 방문자 수만", "B. 시각·요일만", "C. 시각·요일 + 방문자 수"],
                                     index=2, key="m_feat")
            train_pct = c3_.slider("학습 비율(%)", 60, 90, 80, 5, key="m_split")
            depth = c4_.slider("트리 깊이", 2, 12, 6, key="m_depth")
            trees = st.slider("나무 수 (랜덤 포레스트·부스팅)", 20, 300, 100, 20, key="m_trees")

            st.markdown("**② 성능 개선 옵션**")
            o1, o2, o3, o4 = st.columns(4)
            opt_cyc = o1.checkbox("시각 sin/cos", value=False, key="o_cyc",
                                  help="23시와 0시가 가깝다는 것을 모델이 알게 합니다.")
            opt_oh = o2.checkbox("시각 원-핫", value=False, key="o_oh",
                                 help="0~23시를 각각 따로 구분하는 열로 만듭니다.")
            opt_wk = o3.checkbox("주말 여부 추가", value=False, key="o_wk")
            opt_detr = o4.checkbox("날씨 효과 제거", value=False, key="o_detr",
                                   help="정답에서 그날의 평균을 빼, 하루 안에서의 변화만 예측합니다.")
            run_cv = st.checkbox("시간 순서 교차검증도 실행 (조금 느림)", key="m_cv")
            
            cfg = dict(feat_set=feat_set, train_pct=train_pct, depth=depth, trees=trees,
                       opt_cyc=opt_cyc, opt_oh=opt_oh, opt_wk=opt_wk, opt_detr=opt_detr)
            st.session_state["cfg"] = cfg
            
        # ---- 데이터 준비 ----
        d = final.dropna(subset=[target]).sort_values("HOUR").copy()
        d["시각"] = d["HOUR"].dt.hour
        d["요일"] = d["HOUR"].dt.dayofweek
        d["날짜"] = d["HOUR"].dt.date
        y_name = METRICS[target]
        if opt_detr:
            d["_y"] = d[target] - d.groupby("날짜")[target].transform("mean")
            y_name = f"{METRICS[target]} (그날 평균 대비 차이)"
        else:
            d["_y"] = d[target]

        tf = ["시각", "요일"]
        if opt_cyc:
            d["시각_sin"] = np.sin(2 * np.pi * d["시각"] / 24)
            d["시각_cos"] = np.cos(2 * np.pi * d["시각"] / 24)
            tf += ["시각_sin", "시각_cos"]
        if opt_oh:
            for h in range(24):
                d[f"시각_{h:02d}시"] = (d["시각"] == h).astype(int)
            tf += [f"시각_{h:02d}시" for h in range(24)]
        if opt_cyc or opt_oh:
            tf.remove("시각")          # 숫자 시각은 대체됨
        if opt_wk:
            d["주말"] = (d["요일"] >= 5).astype(int)
            tf.append("주말")
        cols = {"A": ["VISITOR_MEAN"], "B": tf, "C": tf + ["VISITOR_MEAN"]}[feat_set[0]]

        if len(d) < 50 or d["HOUR"].nunique() < 3:
            st.info("시간 구간이 너무 적습니다. 기간을 넓혀 보세요.")
        else:
            times = np.sort(d["HOUR"].unique())
            cut = times[max(1, min(len(times) - 1, int(len(times) * train_pct / 100)))]
            tr, te = d[d["HOUR"] < cut], d[d["HOUR"] >= cut]
            if len(tr) < 20 or len(te) < 10:
                st.info("학습 또는 테스트 행이 너무 적습니다. 비율을 조정하거나 기간을 넓혀 보세요.")
            else:
                ytr, yte = tr["_y"], te["_y"]

                # ---- 계산 ----
                rows, preds = [], {}
                base = np.full(len(yte), ytr.mean())
                rows.append(("베이스라인: 평균 예측", "기준선", *metrics_of(yte, base)))
                preds["베이스라인: 평균 예측"] = base
                hmean = tr.groupby("시각")["_y"].mean()
                hb = te["시각"].map(hmean).fillna(ytr.mean()).values
                rows.append(("베이스라인: 시각별 평균", "기준선", *metrics_of(yte, hb)))
                preds["베이스라인: 시각별 평균"] = hb
                for name, mdl in make_models(depth, trees).items():
                    mdl.fit(tr[cols], ytr)
                    pr = mdl.predict(te[cols])
                    preds[name] = pr
                    rows.append((name, "모델", *metrics_of(yte, pr)))
                res = pd.DataFrame(rows, columns=["모델", "구분", "MAE", "RMSE", "R²"])
                base_mae = res.loc[0, "MAE"]
                res["평균 예측 대비 MAE 개선(%)"] = ((base_mae - res["MAE"]) / base_mae * 100).round(1)
                mod = res[res["구분"] == "모델"].sort_values("MAE").reset_index(drop=True)
                mod.insert(0, "순위", range(1, len(mod) + 1))
                best = mod.iloc[0]
                hour_base_mae = res.loc[1, "MAE"]

                # B vs C 비교
                cmp_rows = []
                for nm, cs in [("B", tf), ("C", tf + ["VISITOR_MEAN"])]:
                    for mname, mdl in make_models(depth, trees).items():
                        mdl.fit(tr[cs], ytr)
                        cmp_rows.append((nm, mname, mean_absolute_error(yte, mdl.predict(te[cs]))))
                cmp = pd.DataFrame(cmp_rows, columns=["세트", "모델", "MAE"]).pivot(
                    index="모델", columns="세트", values="MAE")
                cmp["방문자 수 추가 효과(MAE 감소, %)"] = ((cmp["B"] - cmp["C"]) / cmp["B"] * 100).round(1)
                cmp = cmp.rename(columns={"B": "B. 시각·요일만 (MAE)", "C": "C. + 방문자 수 (MAE)"}).reset_index()
                eff_best = cmp.loc[cmp["모델"] == best["모델"], "방문자 수 추가 효과(MAE 감소, %)"].iloc[0]

                st.caption(f"학습 {len(tr):,}행 ({tr['HOUR'].min():%m-%d %H시} ~ {tr['HOUR'].max():%m-%d %H시}) · "
                           f"테스트 {len(te):,}행 ({te['HOUR'].min():%m-%d %H시} ~ {te['HOUR'].max():%m-%d %H시}) · "
                           f"입력 열 {len(cols)}개 · 입력 `{feat_set}`")

                # ---- 요약 카드 ----
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("최고 성능 모델", best["모델"])
                k2.metric("그 모델의 MAE", f"{best['MAE']:.3f}",
                          f"평균 예측 대비 {best['평균 예측 대비 MAE 개선(%)']:+.1f}%", delta_color="off")
                k3.metric("그 모델의 R²", f"{best['R²']:.3f}")
                k4.metric("방문자 수 추가 효과", f"{eff_best:+.1f}%", "B→C, MAE 감소율", delta_color="off")
                beat = best["MAE"] < hour_base_mae
                st.markdown(f"**찾아낸 것:** 최고 모델은 **{best['모델']}** 이고, 시각별 평균 베이스라인(MAE {hour_base_mae:.3f})을 "
                            f"**{'넘었습니다' if beat else '넘지 못했습니다'}**. "
                            f"방문자 수를 추가했을 때 이 모델의 MAE 변화는 **{eff_best:+.1f}%** 입니다. "
                            f"(대상: {y_name})")
                if opt_detr:
                    st.caption("날씨 효과 제거: 그날 전체 평균을 정답에서 뺐습니다. 이 평균에는 테스트 날짜의 값도 쓰이므로, "
                               "미래 예측이 아니라 '하루 안의 변화 설명력'을 보는 분석입니다.")

                t_res, t_plot, t_eff, t_cv, t_info = st.tabs(
                    ["📊 결과표", "📈 예측 그래프", "👥 방문자 수 효과", "🔁 안정성(교차검증)", "📚 모델 원리"])

                with t_res:
                    st.markdown("**모델 순위 (MAE 낮은 순)**")
                    safe_table(mod.drop(columns=["구분"]).round(3))
                    st.markdown("**기준선과 전체 비교**")
                    safe_table(res.drop(columns=["구분"]).round(3))
                    st.caption("MAE·RMSE는 낮을수록, R²는 높을수록 좋습니다. R²가 0 이하면 평균 예측보다 못합니다. "
                               "MAE는 정답과 같은 단위(예: ℃)의 평균 오차라 발표용 대표 지표로 씁니다.")
                    fig_m = px.bar(res, x="모델", y="MAE", color="구분", text=res["MAE"].round(2),
                                   color_discrete_map={"기준선": "#9aa0a6", "모델": "#1f77b4"},
                                   title=f"모델별 MAE ({y_name}, 낮을수록 좋음)")
                    fig_m.update_traces(textposition="outside")
                    st.plotly_chart(fig_m, use_container_width=True)

                with t_plot:
                    pick = st.selectbox("살펴볼 모델", list(preds)[2:], key="m_pick")
                    ts = pd.DataFrame({"HOUR": te["HOUR"].values, "실제값": yte.values, "예측값": preds[pick]})
                    tsg = ts.groupby("HOUR", as_index=False).mean()
                    fig_t = go.Figure()
                    fig_t.add_trace(go.Scatter(x=tsg["HOUR"], y=tsg["실제값"], name="실제값", mode="lines+markers"))
                    fig_t.add_trace(go.Scatter(x=tsg["HOUR"], y=tsg["예측값"], name="예측값", mode="lines+markers"))
                    fig_t.update_layout(title=f"{pick}: 테스트 기간 실제값 vs 예측값 ({y_name}, 시각별 평균)",
                                        xaxis_title="시간", yaxis_title=y_name)
                    st.plotly_chart(fig_t, use_container_width=True)
                    fig_p = px.scatter(ts, x="실제값", y="예측값", opacity=0.5,
                                       title=f"{pick}: 실제값 vs 예측값 (점이 점선에 가까울수록 정확)")
                    lo, hi = ts[["실제값", "예측값"]].min().min(), ts[["실제값", "예측값"]].max().max()
                    fig_p.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="완벽한 예측",
                                               line=dict(color="red", dash="dash")))
                    st.plotly_chart(fig_p, use_container_width=True)
                    resid = ts["예측값"] - ts["실제값"]
                    st.markdown(f"**찾아낸 것:** 평균 오차(예측−실제)는 **{resid.mean():+.3f}** 입니다. "
                                "0에서 멀면 모델이 한쪽으로 치우쳐 예측한다는 뜻입니다(예: 학습·테스트 날씨가 다를 때).")

                with t_eff:
                    st.markdown("**시각·요일만(B) vs 시각·요일 + 방문자 수(C)**")
                    safe_table(cmp.round(3))
                    st.caption("0%에 가까우면 방문자 수는 시각·요일 외에 추가로 알려주는 게 거의 없다는 뜻입니다. "
                               "음수면 오히려 나빠진 것입니다. 이 표가 프로젝트의 핵심 질문에 가장 직접 답합니다.")
                    fig_e = px.bar(cmp, x="모델", y="방문자 수 추가 효과(MAE 감소, %)",
                                   text="방문자 수 추가 효과(MAE 감소, %)",
                                   title="방문자 수를 넣었을 때 MAE 감소율 (%)")
                    fig_e.update_traces(textposition="outside")
                    st.plotly_chart(fig_e, use_container_width=True)
                    lr = LinearRegression().fit(tr[tf + ["VISITOR_MEAN"]], ytr)
                    k = (tf + ["VISITOR_MEAN"]).index("VISITOR_MEAN")
                    st.markdown(f"**선형 회귀:** 다른 입력이 같을 때 방문자 10명 증가당 {y_name} **{lr.coef_[k]*10:+.4f}** 변화")
                    st.caption("R²가 낮거나 음수인 모델에서 나온 계수는 의미를 부여하지 마세요.")

                with t_cv:
                    if not run_cv:
                        st.info("위 설정 칸에서 '시간 순서 교차검증도 실행'을 체크하면 표시됩니다.")
                    else:
                        tscv = TimeSeriesSplit(n_splits=4)
                        dd = d.reset_index(drop=True)
                        cv_rows = []
                        for mname, mdl in make_models(depth, trees).items():
                            maes = []
                            for a, b in tscv.split(dd):
                                mdl.fit(dd.loc[a, cols], dd.loc[a, "_y"])
                                maes.append(mean_absolute_error(dd.loc[b, "_y"], mdl.predict(dd.loc[b, cols])))
                            cv_rows.append((mname, np.mean(maes), np.std(maes), min(maes), max(maes)))
                        cvdf = pd.DataFrame(cv_rows, columns=["모델", "MAE 평균", "MAE 표준편차", "최소", "최대"])
                        safe_table(cvdf.round(3))
                        fig_c = px.bar(cvdf, x="모델", y="MAE 평균", error_y="MAE 표준편차",
                                       title="교차검증 MAE 평균 (막대 위 선은 표준편차)")
                        st.plotly_chart(fig_c, use_container_width=True)
                        st.caption("표준편차가 크면 구간에 따라 성능이 들쭉날쭉한 불안정한 모델입니다. "
                                   "같은 시각 행이 앞뒤 구간에 나뉠 수 있어 위의 단일 분할보다 약간 느슨한 평가입니다.")

                with t_info:
                    st.markdown(
                        "- **베이스라인(평균 예측)**: 항상 학습 데이터 평균을 예측. 이것도 못 넘으면 모델이 무의미합니다.\n"
                        "- **베이스라인(시각별 평균)**: 시각마다 학습 데이터의 평균을 예측. 방문자 수의 가치를 엄격하게 보는 기준입니다.\n"
                        "- **선형 회귀**: 직선 관계를 가정하고 오차 제곱이 가장 작은 직선을 찾음. 해석이 쉬움.\n"
                        "- **결정 트리**: '시각이 14시 이상인가?' 같은 질문으로 데이터를 나눠 구간별 평균을 예측. `max_depth`가 깊을수록 과적합 위험.\n"
                        "- **랜덤 포레스트**: 조금씩 다른 트리 여러 개의 예측을 평균. `n_estimators`, `max_depth`, `min_samples_leaf`.\n"
                        "- **그래디언트 부스팅**: 나무를 순서대로 만들며 앞 나무의 오차를 다음 나무가 보정. `max_iter`, `max_depth`, `learning_rate`.\n\n"
                        "**개선 옵션의 뜻**\n"
                        "- *시각 sin/cos*: 0시와 23시가 이어진 원이라는 것을 숫자로 표현.\n"
                        "- *시각 원-핫*: 시각마다 따로 계수를 줘서 '시각별 평균'과 비슷한 정보를 선형 모델도 쓰게 함.\n"
                        "- *주말 여부*: 평일과 주말의 차이를 반영.\n"
                        "- *날씨 효과 제거*: 그날 평균을 빼서 날씨 변화가 아닌 하루 안의 변화만 보게 함.")
# ---------------- 종합 평가: 모든 환경 값 ----------------
def build_xy(final_df, target, cfg):
    """모델 비교 탭과 같은 규칙으로 입력·정답을 만든다. 실패하면 None."""
    d = final_df.dropna(subset=[target]).sort_values("HOUR").copy()
    if len(d) < 50 or d["HOUR"].nunique() < 3:
        return None
    d["시각"] = d["HOUR"].dt.hour
    d["요일"] = d["HOUR"].dt.dayofweek
    d["날짜"] = d["HOUR"].dt.date
    d["_y"] = (d[target] - d.groupby("날짜")[target].transform("mean")) if cfg["opt_detr"] else d[target]
    tf = ["시각", "요일"]
    if cfg["opt_cyc"]:
        d["시각_sin"] = np.sin(2 * np.pi * d["시각"] / 24)
        d["시각_cos"] = np.cos(2 * np.pi * d["시각"] / 24)
        tf += ["시각_sin", "시각_cos"]
    if cfg["opt_oh"]:
        for h in range(24):
            d[f"시각_{h:02d}시"] = (d["시각"] == h).astype(int)
        tf += [f"시각_{h:02d}시" for h in range(24)]
    if cfg["opt_cyc"] or cfg["opt_oh"]:
        tf.remove("시각")
    if cfg["opt_wk"]:
        d["주말"] = (d["요일"] >= 5).astype(int)
        tf.append("주말")
    cols = {"A": ["VISITOR_MEAN"], "B": tf, "C": tf + ["VISITOR_MEAN"]}[cfg["feat_set"][0]]
    times = np.sort(d["HOUR"].unique())
    cut = times[max(1, min(len(times) - 1, int(len(times) * cfg["train_pct"] / 100)))]
    tr, te = d[d["HOUR"] < cut], d[d["HOUR"] >= cut]
    if len(tr) < 20 or len(te) < 10:
        return None
    return tr, te, cols


def eval_target(final_df, target, cfg):
    """한 환경 값에 대해 {모델: MAE}와 두 기준선 MAE를 반환."""
    out = build_xy(final_df, target, cfg)
    if out is None:
        return None
    tr, te, cols = out
    ytr, yte = tr["_y"], te["_y"]
    mae = {"평균 예측": mean_absolute_error(yte, np.full(len(yte), ytr.mean()))}
    hmean = tr.groupby("시각")["_y"].mean()
    mae["시각별 평균"] = mean_absolute_error(yte, te["시각"].map(hmean).fillna(ytr.mean()).values)
    for name, mdl in make_models(cfg["depth"], cfg["trees"]).items():
        mdl.fit(tr[cols], ytr)
        mae[name] = mean_absolute_error(yte, mdl.predict(te[cols]))
    return mae


with tab_all:
    st.subheader("모든 환경 값에서 모델을 종합 평가")
    st.markdown("환경 값마다 모델을 만들고, **기준선 대비 MAE 개선율(%)** 을 점수로 삼아 합산합니다. "
                "단위가 다른 열(℃, lux, g)을 공정하게 더하기 위해 MAE 대신 개선율을 씁니다. "
                "설정(입력 세트·학습 비율·깊이·옵션)은 **🤖 모델 비교 탭의 현재 설정**을 그대로 씁니다.")
    cfg = st.session_state.get("cfg")
    if cfg is None:
        st.info("먼저 '🤖 모델 비교' 탭을 열어 설정을 한 번 확인하세요.")
    elif not METRICS or len(final) < 50:
        st.info("행이 부족합니다(50행 미만).")
    else:
        base_choice = st.radio("점수 기준선", ["시각별 평균 (엄격, 추천)", "평균 예측 (느슨)"], horizontal=True)
        bkey = "시각별 평균" if base_choice.startswith("시각별") else "평균 예측"
        if not cfg["opt_detr"]:
            st.warning("'날씨 효과 제거'가 꺼져 있습니다. 날짜 간 날씨 차이가 점수를 흔들 수 있으니, "
                       "켠 상태와 꺼진 상태를 둘 다 돌려 log에 기록하세요.")
        st.caption(f"현재 설정: 입력 {cfg['feat_set']} · 학습 {cfg['train_pct']}% · 깊이 {cfg['depth']} · "
                   f"나무 {cfg['trees']} · sin/cos {cfg['opt_cyc']} · 원-핫 {cfg['opt_oh']} · "
                   f"주말 {cfg['opt_wk']} · 날씨 제거 {cfg['opt_detr']}")

        if st.button("🏁 모든 환경 값 평가 실행", type="primary"):
            all_mae, skipped = {}, []
            bar = st.progress(0, text="평가 중...")
            keys = list(METRICS)
            for i, t in enumerate(keys):
                r_ = eval_target(final, t, cfg)
                if r_ is None:
                    skipped.append(METRICS[t])
                else:
                    all_mae[t] = r_
                bar.progress((i + 1) / len(keys), text=f"{METRICS[t]} 완료")
            bar.empty()
            st.session_state["all_mae"] = (all_mae, skipped, cfg)

        if "all_mae" in st.session_state:
            all_mae, skipped, used_cfg = st.session_state["all_mae"]
            if used_cfg != cfg:
                st.warning("모델 비교 탭의 설정이 바뀌었습니다. 아래 결과는 이전 설정 기준이니 다시 실행하세요.")
            if skipped:
                st.caption("행이 부족해 제외된 환경 값: " + ", ".join(skipped))
            if not all_mae:
                st.info("평가할 수 있는 환경 값이 없습니다.")
            else:
                model_names = list(make_models(cfg["depth"], cfg["trees"]))
                imp = {}   # 개선율(%)
                for t, m in all_mae.items():
                    b = m[bkey]
                    imp[METRICS[t]] = {n: float(np.clip((b - m[n]) / b * 100, -100, 100)) if b > 0 else np.nan
                                       for n in model_names}
                imp_df = pd.DataFrame(imp).T[model_names]          # 행: 환경 값, 열: 모델
                imp_df = imp_df.dropna(how="all")

                rank_df = imp_df.rank(axis=1, ascending=False, method="min")
                summary = pd.DataFrame({
                    "총합 점수(개선율 합, %)": imp_df.sum(),
                    "평균 개선율(%)": imp_df.mean(),
                    "평균 순위": rank_df.mean(),
                    "1위 횟수": (rank_df == 1).sum(),
                    f"{bkey}를 넘은 환경 값 수": (imp_df > 0).sum(),
                }).sort_values("총합 점수(개선율 합, %)", ascending=False)
                summary.insert(0, "종합 순위", range(1, len(summary) + 1))
                top = summary.index[0]

                st.markdown("### 종합 순위")
                safe_table(summary.reset_index().rename(columns={"index": "모델"}).round(2))
                n_t = len(imp_df)
                st.markdown(f"**찾아낸 것:** 환경 값 {n_t}개를 합산한 종합 1위는 **{top}** "
                            f"(평균 개선율 {summary.loc[top, '평균 개선율(%)']:+.1f}%, "
                            f"1위 {int(summary.loc[top, '1위 횟수'])}회). "
                            f"{bkey}를 넘은 환경 값은 {int(summary.loc[top, f'{bkey}를 넘은 환경 값 수'])}/{n_t}개입니다.")
                if summary["평균 순위"].idxmin() != top:
                    st.warning(f"총합 점수 1위({top})와 평균 순위 1위({summary['평균 순위'].idxmin()})가 다릅니다. "
                               "일부 환경 값의 큰 개선율이 합을 끌어올렸을 수 있으니 아래 표를 확인하세요.")

                st.markdown("### 환경 값별 개선율(%)")
                safe_table(imp_df.reset_index().rename(columns={"index": "환경 값"}).round(1))
                st.caption(f"개선율 = ({bkey} MAE − 모델 MAE) ÷ {bkey} MAE × 100. "
                           "양수면 기준선보다 나은 것이고, 음수면 못한 것입니다. 극단값은 -100~100%로 잘랐습니다.")

                fig_h = px.imshow(imp_df.round(1), text_auto=True, aspect="auto",
                                  color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                                  title=f"환경 값 × 모델 개선율(%) (기준선: {bkey})")
                st.plotly_chart(fig_h, use_container_width=True)
                fig_s = px.bar(summary.reset_index().rename(columns={"index": "모델"}),
                               x="모델", y="평균 개선율(%)", text="평균 개선율(%)",
                               title="모델별 평균 개선율(%) (높을수록 좋음)")
                fig_s.update_traces(texttemplate="%{text:.1f}", textposition="outside")
                st.plotly_chart(fig_s, use_container_width=True)

                st.markdown("### 해석할 때 주의")
                st.markdown(
                    "- 이 점수는 **MAE 개선율만** 쓴 것입니다. 선생님 질문(방문자 수의 영향)에 답하려면 입력 세트를 B와 C로 각각 돌려 비교해야 합니다.\n"
                    "- 총합은 환경 값 개수가 많을수록 커지니, 서로 다른 구·기간의 총합끼리 비교하지 말고 **평균 개선율**을 쓰세요.\n"
                    "- 열마다 테스트 행 수가 다르고(결측 때문), 한 번 나눈 평가라 순위가 약간 바뀔 수 있습니다.\n"
                    "- 하이퍼파라미터(깊이·나무 수)는 모든 환경 값에 같은 값을 씁니다. 열별로 최적이 아닐 수 있습니다.")
                
with tab_raw:
    if st.checkbox("원본·병합 표 보기 (느릴 수 있음)"):
        st.subheader("병합 데이터")
        show(ko(merged))
        st.subheader("환경정보 원본")
        show(ko(env_raw))
        st.subheader("유동인구 원본")
        show(ko(pop_raw))
# main.py의 env_raw, pop_raw가 만들어진 직후에 한 번만 실행하고 지워도 됩니다
env_raw.to_csv("data/env_raw_mapo_1101_1114.csv", index=False)
pop_raw.to_csv("data/pop_raw_mapo_1101_1114.csv", index=False)
