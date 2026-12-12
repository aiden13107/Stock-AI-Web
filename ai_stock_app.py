import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# =========================================================
# 1. 경로 설정 (multi_stock_results 우선, 없으면 기존 경로 폴백)
# =========================================================
CANDIDATE_SIGNALS_FILES = [
    Path("multi_stock_results/results/latest_signals.csv"),
    Path("intraday_dynamic_results/results/latest_signals_1d.csv"),
]

CANDIDATE_METRICS_FILES = [
    Path("multi_stock_results/results/backtest_by_stock.csv"),
    Path("intraday_dynamic_results/results/backtest_by_stock.csv"),
]

CANDIDATE_CURVE_FILES = [
    Path("multi_stock_results/results/portfolio_curve.csv"),
    Path("intraday_dynamic_results/results/portfolio_curve.csv"),
]

INITIAL_CASH = 10_000_000


def resolve_existing_file(candidates):
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


SIGNALS_FILE = resolve_existing_file(CANDIDATE_SIGNALS_FILES)
METRICS_FILE = resolve_existing_file(CANDIDATE_METRICS_FILES)
CURVE_FILE = resolve_existing_file(CANDIDATE_CURVE_FILES)


# =========================================================
# 2. 데이터 로드 및 정리
# =========================================================
def normalize_ticker(val: str) -> str:
    s = str(val).strip().upper()
    if s.isdigit() and len(s) < 6:
        return s.zfill(6)
    return s


def normalize_market_group(market_val: str) -> str:
    m = str(market_val).strip().upper()
    if m in {"KR", "KOSPI", "KOSDAQ", "KONEX"}:
        return "KR"
    if m in {"US", "NASDAQ", "NYSE", "AMEX"}:
        return "US"
    return m if m else "UNKNOWN"


def load_signals():
    if not SIGNALS_FILE.exists():
        return None

    df = pd.read_csv(
        SIGNALS_FILE,
        dtype={"Ticker": str},
        encoding="utf-8-sig"
    )

    if "Dynamic_Score" not in df.columns and "Dynamism_Score" in df.columns:
        df["Dynamic_Score"] = df["Dynamism_Score"]

    if "Date" not in df.columns and "Datetime" in df.columns:
        df["Date"] = pd.to_datetime(df["Datetime"], errors="coerce").dt.strftime("%Y-%m-%d")

    required_columns = [
        "Ticker",
        "Name",
        "Market",
        "Date",
        "Close",
        "Up_Probability",
        "Expected_Return_Pct"
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        st.error(f"CSV에 필요한 컬럼이 없습니다: {missing_columns}")
        return None

    df["Ticker"] = df["Ticker"].fillna("").apply(normalize_ticker)
    df["Name"] = df["Name"].fillna("").astype(str).str.strip()
    df["Market"] = df["Market"].fillna("").astype(str).str.strip().str.upper()
    df["Market_Group"] = df["Market"].apply(normalize_market_group)
    df["Date"] = df["Date"].fillna("").astype(str).str.strip()

    for col in ["Up_Probability", "Expected_Return_Pct", "Close", "Dynamic_Score", "Volatility_20", "Daily_Range", "Volume_Ratio"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["Ticker"] != ""].copy()

    df["상승확률(%)"] = (df["Up_Probability"] * 100).round(2)
    df["예상 상승률(%)"] = df["Expected_Return_Pct"].round(2)
    if "Dynamic_Score" in df.columns:
        df["역동성 점수"] = df["Dynamic_Score"].round(2)

    return df


# =========================================================
# 3. Streamlit 대시보드
# =========================================================
def run_streamlit_app():
    st.set_page_config(
        page_title="AI 역동적 종목 대시보드 (KR+US)",
        page_icon="⚡",
        layout="wide"
    )

    st.title("⚡ AI 역동적 상승 유망 종목 대시보드 (국내 + 미국)")
    st.caption(f"현재 불러온 결과 파일: `{SIGNALS_FILE}`")

    signals = load_signals()

    if signals is None:
        st.warning("분석 결과 파일(`multi_stock_results/results/latest_signals.csv`)을 찾을 수 없습니다.")
        st.code("python ai_train.py")
        return

    if signals.empty:
        st.warning("분석 결과가 비어 있습니다.")
        return

    # =====================================================
    # 4. 사이드바: 보유 종목 + 역동성 필터 설정
    # =====================================================
    BUY_THRESHOLD = 0.55
    SELL_THRESHOLD = 0.45

    with st.sidebar:
        st.header("💼 보유 종목 설정")

        holdings_input = st.text_input(
            "보유 종목 코드",
            placeholder="예: 005930, 000660, AAPL, NVDA",
            help="보유 중인 국내 6자리 종목코드 또는 미국 티커를 쉼표로 구분해 입력하세요."
        )

        user_holdings = {
            normalize_ticker(x)
            for x in holdings_input.split(",")
            if x.strip()
        }

        if user_holdings:
            st.success(f"등록된 보유 종목: {len(user_holdings)}개")

        st.divider()

        st.header("⚡ 역동성 필터 (밋밋한 종목 제외)")
        has_dynamic = "역동성 점수" in signals.columns and signals["역동성 점수"].notna().any()

        if has_dynamic:
            min_score_val = float(signals["역동성 점수"].min())
            max_score_val = float(signals["역동성 점수"].max())
            default_score_val = float(signals["역동성 점수"].quantile(0.2))
            if min_score_val >= max_score_val:
                min_score_val = 0.0
                max_score_val = 10.0
                default_score_val = 0.0

            min_dynamic_score = st.slider(
                "최소 역동성 점수",
                min_value=round(min_score_val, 2),
                max_value=round(max_score_val, 2),
                value=round(max(min_score_val, min(default_score_val, max_score_val)), 2),
                step=0.5,
                help="점수가 높을수록 변동폭·거래량·단기 모멘텀이 활발한 종목입니다."
            )
        else:
            min_dynamic_score = 0.0

        min_up_prob = st.slider(
            "최소 상승확률 (%)",
            min_value=0.0,
            max_value=95.0,
            value=0.0,
            step=1.0
        )

        only_positive_exp = st.checkbox("예상 상승률 양수(+) 종목만 보기", value=False)

        st.divider()
        st.markdown("**모델 기준**")
        st.write("매수 검토: 상승확률 ≥ 55%")
        st.write("매도 검토: 상승확률 ≤ 45%")

    def dynamic_signal(row):
        ticker = normalize_ticker(row["Ticker"])
        up_prob = row["Up_Probability"]
        holding = ticker in user_holdings

        if pd.isna(up_prob):
            return "데이터 없음"
        if holding and up_prob <= SELL_THRESHOLD:
            return "매도 검토"
        if not holding and up_prob >= BUY_THRESHOLD:
            return "매수 검토"
        if holding:
            return "보유"
        return "관망"

    signals["Signal"] = signals.apply(dynamic_signal, axis=1)
    signals["보유여부"] = signals["Ticker"].isin(user_holdings)

    dynamic_mask = pd.Series(True, index=signals.index)
    if has_dynamic:
        dynamic_mask &= signals["역동성 점수"].fillna(-1) >= min_dynamic_score
    dynamic_mask &= signals["상승확률(%)"].fillna(-1) >= min_up_prob
    if only_positive_exp:
        dynamic_mask &= signals["예상 상승률(%)"].fillna(-999) > 0

    active_signals = signals[dynamic_mask].copy()
    if active_signals.empty:
        active_signals = signals.copy()
        st.info("슬라이더 조건에 맞는 종목이 없어 전체 분석 종목을 표시합니다.")

    kr_active = active_signals[active_signals["Market_Group"] == "KR"].copy()
    kr_all = signals[signals["Market_Group"] == "KR"].copy()
    us_active = active_signals[active_signals["Market_Group"] == "US"].copy()

    # =====================================================
    # 5. 데이터 진단
    # =====================================================
    with st.expander("데이터 상태 확인", expanded=False):
        st.write("읽어온 파일:")
        st.code(str(SIGNALS_FILE.resolve()))

        st.write(
            "전체 종목 수:", len(signals),
            "| 국내 종목 수:", len(kr_all),
            "| 필터 통과 종목 수:", len(active_signals),
            f"(국내 {len(kr_active)}개 / 미국 {len(us_active)}개)"
        )

        st.dataframe(
            signals["Market"]
            .value_counts(dropna=False)
            .rename_axis("Market")
            .reset_index(name="전체 종목 수"),
            hide_index=True
        )

        preview_cols = [
            c for c in ["Ticker", "Name", "Market", "Date", "Close", "역동성 점수", "상승확률(%)", "예상 상승률(%)"]
            if c in active_signals.columns
        ]
        st.dataframe(active_signals[preview_cols].head(20), width="stretch", hide_index=True)

    # =====================================================
    # 6. 상단 KPI
    # =====================================================
    buy_candidates = active_signals[active_signals["Signal"] == "매수 검토"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("역동적 대상 종목", f"{len(active_signals):,}개", delta=f"국내 {len(kr_active):,}개")
    col2.metric("매수 검토 종목", f"{len(buy_candidates):,}개")

    latest_date = active_signals["Date"].dropna().max() if not active_signals["Date"].dropna().empty else "-"
    col3.metric("기준 일자", str(latest_date))

    if has_dynamic and not active_signals.empty:
        top_dyn = active_signals.sort_values("역동성 점수", ascending=False).iloc[0]
        col4.metric("최고 역동성 종목", f"{top_dyn['Name'] or top_dyn['Ticker']} ({top_dyn['역동성 점수']}점)")
    else:
        top_stock = active_signals.sort_values("Up_Probability", ascending=False).iloc[0]
        col4.metric("최고 상승 확률 종목", f"{top_stock['Name'] or top_stock['Ticker']} ({top_stock['상승확률(%)']}%)")

    st.divider()

    # =====================================================
    # 7. 탭
    # =====================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔥 역동적 상승 유망 종목",
        "🇰🇷 국내 역동적 종목",
        "📊 모의투자 성과",
        "🔍 전체 종목 검색"
    ])

    rename_map = {
        "Ticker": "종목코드",
        "Name": "종목명",
        "Market": "시장",
        "Date": "기준일",
        "Close": "종가",
        "역동성 점수": "역동성 점수",
        "상승확률(%)": "상승확률(%)",
        "예상 상승률(%)": "예상 상승률(%)",
        "Signal": "AI 시그널"
    }

    with tab1:
        st.subheader("AI 역동적 종목 랭킹 (국내 + 미국)")

        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            group_options = sorted(active_signals["Market_Group"].dropna().unique().tolist())
            group_filter = st.multiselect(
                "시장 구분 선택 (KR / US)",
                options=group_options,
                default=group_options
            )

        with f_col2:
            signal_options = ["매수 검토", "보유", "관망", "매도 검토", "데이터 없음"]
            signal_filter = st.multiselect(
                "AI 시그널",
                options=signal_options,
                default=["매수 검토", "보유", "관망", "매도 검토"]
            )

        with f_col3:
            sort_choices = ["상승확률(%)", "예상 상승률(%)"]
            if has_dynamic:
                sort_choices = ["역동성 점수", "상승확률(%)", "예상 상승률(%)"]
            sort_by = st.selectbox("정렬 기준", options=sort_choices, index=0, key="tab1_sort")

        filtered = active_signals[
            active_signals["Market_Group"].isin(group_filter)
            & active_signals["Signal"].isin(signal_filter)
        ].copy()

        filtered = filtered.sort_values(
            [sort_by, "상승확률(%)"], ascending=[False, False]
        ).head(50)

        display_cols = [
            c for c in [
                "Ticker", "Name", "Market", "Date", "Close",
                "역동성 점수", "상승확률(%)", "예상 상승률(%)", "Signal"
            ]
            if c in filtered.columns
        ]

        st.write(f"표시 종목: {len(filtered)}개")

        if filtered.empty:
            st.warning("선택한 시장 및 시그널 조건에 해당하는 종목이 없습니다.")
        else:
            st.dataframe(
                filtered[display_cols].rename(columns=rename_map),
                width="stretch",
                hide_index=True
            )

    with tab2:
        st.subheader("🇰🇷 국내 종목 역동적 랭킹")
        if kr_all.empty:
            st.warning("현재 CSV에 국내(KR / KOSPI / KOSDAQ) 종목이 없습니다. `.env`에 `KRX_ID`, `KRX_PW`를 설정한 뒤 분석 스크립트를 실행해 주세요.")
        else:
            kr_sub_markets = sorted(kr_all["Market"].dropna().unique().tolist())
            selected_kr_markets = st.multiselect(
                "국내 세부 시장 선택",
                options=kr_sub_markets,
                default=kr_sub_markets,
                key="kr_market_filter"
            )

            kr_view = kr_active[kr_active["Market"].isin(selected_kr_markets)].copy()
            sort_col_kr = "역동성 점수" if has_dynamic else "상승확률(%)"
            kr_view = kr_view.sort_values(
                [sort_col_kr, "상승확률(%)"], ascending=[False, False]
            ).head(50)

            kr_cols = [
                c for c in [
                    "Ticker", "Name", "Market", "Date", "Close",
                    "역동성 점수", "상승확률(%)", "예상 상승률(%)", "Signal"
                ]
                if c in kr_view.columns
            ]
            st.write(f"표시 국내 종목: {len(kr_view)}개 (전체 국내 {len(kr_all):,}개 중 필터 통과 {len(kr_active):,}개)")
            st.dataframe(
                kr_view[kr_cols].rename(columns=rename_map),
                width="stretch",
                hide_index=True
            )

    with tab3:
        if CURVE_FILE.exists() and METRICS_FILE.exists():
            curve_df = pd.read_csv(CURVE_FILE)
            metrics_df = pd.read_csv(METRICS_FILE, dtype={"Ticker": str})

            if not curve_df.empty and "Equity" in curve_df.columns:
                final_equity = curve_df["Equity"].iloc[-1]
                total_ret = (final_equity / INITIAL_CASH - 1) * 100
                st.subheader(f"포트폴리오 누적 자산 (수익률: {total_ret:+.2f}%)")
                st.line_chart(curve_df.set_index("Date")["Equity"])

            if not metrics_df.empty:
                metrics_df["Ticker"] = metrics_df["Ticker"].apply(normalize_ticker)
                metrics_df["AI 수익률(%)"] = (metrics_df["AI_Return"] * 100).round(2)
                metrics_df["단순보유 수익률(%)"] = (metrics_df["BuyHold_Return"] * 100).round(2)
                metrics_df["최대낙폭 MDD(%)"] = (metrics_df["MDD"] * 100).round(2)
                metrics_df["정확도(%)"] = (metrics_df["Accuracy"] * 100).round(2)

                top_metrics = metrics_df.sort_values("AI_Return", ascending=False).head(20)
                st.subheader("백테스트 수익률 상위 종목")
                st.dataframe(
                    top_metrics[[
                        "Ticker", "Name", "Market",
                        "AI 수익률(%)", "단순보유 수익률(%)",
                        "최대낙폭 MDD(%)", "정확도(%)"
                    ]],
                    width="stretch",
                    hide_index=True
                )
        else:
            st.info("백테스트 결과 파일이 아직 없습니다.")

    with tab4:
        st.subheader("전체 분석 종목 검색 (국내 + 미국)")

        search_query = st.text_input(
            "종목명 또는 티커 검색",
            placeholder="예: 삼성전자, 005930, AAPL, NVDA"
        )

        search_market = st.selectbox(
            "검색 시장 구분",
            options=["전체", "KR (국내)", "US (미국)"]
        )

        res = signals.copy()
        if search_market == "KR (국내)":
            res = res[res["Market_Group"] == "KR"]
        elif search_market == "US (미국)":
            res = res[res["Market_Group"] == "US"]

        if search_query.strip():
            query = search_query.strip()
            res = res[
                res["Name"].str.contains(query, case=False, na=False)
                | res["Ticker"].str.contains(query, case=False, na=False)
            ]

        st.write(f"검색 결과: {len(res)}개")
        search_cols = [
            c for c in [
                "Ticker", "Name", "Market", "Date", "Close",
                "역동성 점수", "상승확률(%)", "예상 상승률(%)", "Signal"
            ]
            if c in res.columns
        ]
        st.dataframe(
            res[search_cols].rename(columns=rename_map),
            width="stretch",
            hide_index=True
        )


if __name__ == "__main__":
    run_streamlit_app()