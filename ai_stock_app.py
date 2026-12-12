import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# =========================================================
# 1. 경로 설정 (일봉 분석 결과 기준)
# =========================================================
BASE_DIR = Path("intraday_dynamic_results")
OUTPUT_DIR = BASE_DIR / "results"

SIGNALS_FILE = OUTPUT_DIR / "latest_signals_1d.csv"
METRICS_FILE = OUTPUT_DIR / "backtest_by_stock.csv"
CURVE_FILE = OUTPUT_DIR / "portfolio_curve.csv"

INITIAL_CASH = 10_000_000


# =========================================================
# 2. 데이터 로드 및 정리
# =========================================================
def load_signals():
    if not SIGNALS_FILE.exists():
        return None

    df = pd.read_csv(
        SIGNALS_FILE,
        dtype={"Ticker": str},
        encoding="utf-8-sig"
    )

    # 컬럼명 호환 처리 (Dynamism_Score -> Dynamic_Score)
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

    df["Ticker"] = df["Ticker"].fillna("").astype(str).str.strip().str.upper()
    df["Name"] = df["Name"].fillna("").astype(str).str.strip()
    df["Market"] = df["Market"].fillna("").astype(str).str.strip().str.upper()
    df["Date"] = df["Date"].fillna("").astype(str).str.strip()

    for col in ["Up_Probability", "Expected_Return_Pct", "Close", "Dynamic_Score"]:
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
        page_title="AI 일봉 역동적 종목 대시보드",
        page_icon="⚡",
        layout="wide"
    )

    st.title("⚡ AI 일봉 역동적 상승 유망 종목 대시보드")
    st.caption("일봉(1d) 데이터와 역동성 지표를 기반으로 움직임이 살아있는 종목을 분석합니다.")

    signals = load_signals()

    if signals is None:
        st.warning("일봉 분석 결과 파일(`latest_signals_1d.csv`)을 찾을 수 없거나 필수 컬럼이 없습니다.")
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
            placeholder="예: AAPL, MSFT, NVDA, TSLA",
            help="보유 중인 티커를 쉼표로 구분해 입력하세요."
        )

        user_holdings = {
            x.strip().upper()
            for x in holdings_input.split(",")
            if x.strip()
        }

        if user_holdings:
            st.success(f"등록된 보유 종목: {len(user_holdings)}개")

        st.divider()

        st.header("⚡ 역동성 필터 (밋밋한 종목 제외)")
        has_dynamic = "역동성 점수" in signals.columns and signals["역동성 점수"].notna().any()

        if has_dynamic:
            min_score_val = float(signals["역동성 점수"].quantile(0.25))
            max_score_val = float(signals["역동성 점수"].max())
            if min_score_val >= max_score_val:
                min_score_val = 0.0
                max_score_val = max(10.0, min_score_val + 1.0)

            min_dynamic_score = st.slider(
                "최소 역동성 점수",
                min_value=round(min_score_val, 2),
                max_value=round(max_score_val, 2),
                value=round(min_score_val, 2),
                step=0.5,
                help="점수가 높을수록 변동폭·거래량·단기 모멘텀이 활발한 종목입니다."
            )
        else:
            min_dynamic_score = 0.0

        min_up_prob = st.slider(
            "최소 상승확률 (%)",
            min_value=0.0,
            max_value=95.0,
            value=50.0,
            step=1.0
        )

        only_positive_exp = st.checkbox("예상 상승률 양수(+) 종목만 보기", value=False)

        st.divider()
        st.markdown("**모델 기준**")
        st.write("매수 검토: 상승확률 ≥ 55%")
        st.write("매도 검토: 상승확률 ≤ 45%")

    def dynamic_signal(row):
        ticker = str(row["Ticker"]).strip().upper()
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

    # 역동성 및 확률 필터 적용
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

    # =====================================================
    # 5. 데이터 진단
    # =====================================================
    with st.expander("데이터 상태 확인", expanded=False):
        st.write("읽어온 파일:")
        st.code(str(SIGNALS_FILE.resolve()))

        st.write("전체 종목 수:", len(signals), "| 필터 통과 종목 수:", len(active_signals))

        st.write("시장별 종목 수:")
        st.dataframe(
            active_signals["Market"]
            .value_counts(dropna=False)
            .rename_axis("Market")
            .reset_index(name="종목 수"),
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
    col1.metric("역동적 대상 종목", f"{len(active_signals):,}개", delta=f"전체 {len(signals):,}개 중")
    col2.metric("매수 검토 종목", f"{len(buy_candidates):,}개")

    latest_date = active_signals["Date"].dropna().max() if not active_signals["Date"].dropna().empty else "-"
    col3.metric("기준 일자", str(latest_date))

    if has_dynamic:
        top_dyn = active_signals.sort_values("역동성 점수", ascending=False).iloc[0]
        col4.metric("최고 역동성 종목", f"{top_dyn['Ticker']} ({top_dyn['역동성 점수']}점)")
    else:
        top_stock = active_signals.sort_values("Up_Probability", ascending=False).iloc[0]
        col4.metric("최고 상승 확률 종목", f"{top_stock['Ticker']} ({top_stock['상승확률(%)']}%)")

    st.divider()

    # =====================================================
    # 7. 탭
    # =====================================================
    tab1, tab2, tab3 = st.tabs([
        "🔥 역동적 상승 유망 종목",
        "📊 모의투자 성과",
        "🔍 전체 종목 검색"
    ])

    with tab1:
        st.subheader("AI 일봉 역동적 종목 랭킹")

        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            market_options = sorted(active_signals["Market"].dropna().unique().tolist())
            market_filter = st.multiselect(
                "시장 선택",
                options=market_options,
                default=market_options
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
            sort_by = st.selectbox("정렬 기준", options=sort_choices, index=0)

        filtered = active_signals[
            active_signals["Market"].isin(market_filter)
            & active_signals["Signal"].isin(signal_filter)
        ].copy()

        filtered = filtered.sort_values(
            [sort_by, "상승확률(%)"], ascending=[False, False]
        ).head(30)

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
            st.dataframe(
                filtered[display_cols].rename(columns=rename_map),
                width="stretch",
                hide_index=True
            )

    with tab2:
        if CURVE_FILE.exists() and METRICS_FILE.exists():
            curve_df = pd.read_csv(CURVE_FILE)
            metrics_df = pd.read_csv(METRICS_FILE, dtype={"Ticker": str})

            if not curve_df.empty and "Equity" in curve_df.columns:
                final_equity = curve_df["Equity"].iloc[-1]
                total_ret = (final_equity / INITIAL_CASH - 1) * 100
                st.subheader(f"포트폴리오 누적 자산 (수익률: {total_ret:+.2f}%)")
                st.line_chart(curve_df.set_index("Date")["Equity"])

            if not metrics_df.empty:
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

    with tab3:
        st.subheader("전체 분석 종목 검색")

        search_query = st.text_input(
            "종목명 또는 티커 검색",
            placeholder="예: AAPL, MSFT, Apple"
        )

        search_market = st.selectbox(
            "검색 시장",
            options=["전체"] + sorted(signals["Market"].dropna().unique().tolist())
        )

        res = signals.copy()
        if search_market != "전체":
            res = res[res["Market"] == search_market]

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
        st.dataframe(res[search_cols], width="stretch", hide_index=True)


if __name__ == "__main__":
    run_streamlit_app()