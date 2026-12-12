import os
import time
import warnings
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import FinanceDataReader as fdr
import yfinance as yf
from dotenv import load_dotenv
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

# 프로젝트 폴더의 .env를 먼저 읽기
PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE)

# KRX 로그인 환경변수
KRX_ID = os.getenv("KRX_ID", "").strip()
KRX_PW = os.getenv("KRX_PW", "").strip()

if KRX_ID and KRX_PW:
    from pykrx import stock
else:
    stock = None
    print("KRX 인증 정보가 없습니다. 국내 주식 분석은 건너뜁니다.")

warnings.filterwarnings("ignore")

# =========================================================
# 설정
# =========================================================
KRX_API_KEY = os.getenv("KRX_API_KEY", "")
KRX_API_URL = "https://data-dbg.krx.co.kr/svc/apis/sto/stk_bydd_trd"

START_DATE = "20180101"
END_DATE = datetime.now().strftime("%Y%m%d")

TARGET_MARKETS = ["KR", "US"]

BUY_THRESHOLD = 0.55
SELL_THRESHOLD = 0.45

MIN_TRAIN_ROWS = 300
MAX_ROWS_PER_STOCK = 1500  # 종목당 최근 1,500거래일(~6년)만 사용해 메모리·학습 시간 최적화

# 역동적 종목 필터 설정 (완화된 기본값)
ENABLE_DYNAMIC_FILTER = True
MIN_VOLATILITY_20 = 0.015              # 최근 20일 일간수익률 표준편차 >= 1.5%
MIN_DAILY_RANGE = 0.02                 # 최근일 (고가-저가)/종가 >= 2.0%
MIN_VOLUME_RATIO = 0.90                # 최근일 거래량 / 20일 평균 거래량 >= 0.90배
MIN_ABS_RETURN_5 = 0.02                # 최근 5거래일 절대 수익률 >= 2.0%
MIN_KR_TRADING_VALUE = 300_000_000     # 국내 최소 최근일 추정 거래대금(3억원)
MIN_US_TRADING_VALUE = 500_000         # 미국 최소 최근일 추정 거래대금(50만 달러)

MAX_STOCKS = None          # 테스트 시 200 등으로 제한 가능
MAX_WORKERS = 6            # 데이터 수집 + 피처 계산 병렬 워커 수
REQUEST_DELAY = 0.08       # 실제 원격 API 호출 시에만 적용되는 대기 시간
HOLDINGS = set()

BASE_DIR = PROJECT_DIR / "multi_stock_results"
CACHE_DIR = BASE_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "results"

for folder in (CACHE_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

SIGNALS_FILE = OUTPUT_DIR / "latest_signals.csv"

FEATURE_COLS = [
    "Return_1", "Return_5", "Return_20", "Return_60",
    "MA5_Ratio", "MA20_Ratio", "MA60_Ratio", "MA120_Ratio",
    "MA_Cross", "Long_Trend",
    "RSI", "MACD", "MACD_Diff",
    "Volatility_20", "Volatility_60",
    "Volume_Change", "Volume_Ratio", "Log_Volume",
    "Daily_Range", "Open_Close_Ratio",
    "Market_Code"
]


# =========================================================
# 통합 모델 생성
# =========================================================
def create_global_classifier():
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=42
    )


def create_global_regressor():
    return HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=43
    )


# =========================================================
# 안전한 CSV 저장
# =========================================================
def save_csv_safely(data, path, index=False, index_label=None):
    path = Path(path)
    temp_path = path.with_name(f"{path.stem}_{os.getpid()}_{time.time_ns()}_temp{path.suffix}")
    data.to_csv(
        temp_path,
        index=index,
        index_label=index_label,
        encoding="utf-8-sig"
    )
    temp_path.replace(path)


# =========================================================
# 데이터 수집 (KRX 및 글로벌 주식 통합)
# =========================================================
def fetch_krx_daily_snapshot(bas_dd):
    if not KRX_API_KEY:
        return pd.DataFrame()

    headers = {"AUTH_KEY": KRX_API_KEY, "Accept": "application/json"}
    params = {"basDd": bas_dd}

    try:
        response = requests.get(
            KRX_API_URL, headers=headers, params=params, timeout=15
        )
        if response.status_code != 200:
            return pd.DataFrame()

        data = response.json().get("OutBlock_1", [])
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        rename_map = {
            "ISU_CD": "Ticker",
            "ISU_SRT_CD": "Ticker",
            "TDD_OPNPRC": "Open",
            "TDD_HGPRC": "High",
            "TDD_LWPRC": "Low",
            "TDD_CLSPRC": "Close",
            "ACC_TRDVOL": "Volume"
        }
        df = df.rename(columns=rename_map)

        required = ["Ticker", "Open", "High", "Low", "Close", "Volume"]
        if not all(column in df.columns for column in required):
            return pd.DataFrame()

        df = df[required].copy()
        df["Ticker"] = df["Ticker"].astype(str).str[-6:].str.zfill(6)

        for column in ["Open", "High", "Low", "Close", "Volume"]:
            df[column] = pd.to_numeric(
                df[column].astype(str)
                .str.replace(",", "", regex=False)
                .replace("-", "0"),
                errors="coerce"
            ).fillna(0)

        df["Date"] = pd.to_datetime(bas_dd, format="%Y%m%d")
        return df

    except Exception as error:
        print(f"KRX snapshot 오류: {error}")
        return pd.DataFrame()


def safe_get_ticker_name(code: str) -> str:
    if stock is None:
        return code
    for _ in range(2):
        try:
            name = stock.get_market_ticker_name(code)
            if isinstance(name, str) and name.strip():
                return name.strip()
        except Exception:
            time.sleep(0.05)
    return code


def get_all_tickers():
    listings = []

    if "KR" in TARGET_MARKETS:
        if stock is None:
            print("KRX 인증 정보가 없어 국내 종목 조회를 생략합니다.")
        else:
            for market in ["KOSPI", "KOSDAQ"]:
                try:
                    listing = None
                    for days_ago in range(15):
                        target_date = (
                            pd.Timestamp.today().normalize()
                            - pd.Timedelta(days=days_ago)
                        ).strftime("%Y%m%d")

                        try:
                            codes = stock.get_market_ticker_list(
                                target_date,
                                market=market
                            )
                        except Exception:
                            codes = None

                        if codes:
                            codes = [str(c).zfill(6) for c in codes]
                            names = [safe_get_ticker_name(c) for c in codes]
                            listing = pd.DataFrame({
                                "Code": codes,
                                "Name": names,
                                "Market": market
                            })
                            break

                    if listing is not None and not listing.empty:
                        listings.append(listing)
                        print(f"{market} 종목 목록: {len(listing)}개")
                    else:
                        print(f"{market} 종목 목록을 가져오지 못했습니다.")

                except Exception as error:
                    print(f"{market} 종목 목록 오류: {error}")

    if "US" in TARGET_MARKETS:
        try:
            listing_nasdaq = fdr.StockListing("NASDAQ")
            listing_nyse = fdr.StockListing("NYSE")
            listing = pd.concat([listing_nasdaq, listing_nyse], ignore_index=True)

            if not listing.empty:
                part = listing[["Symbol", "Name"]].copy()
                part = part.rename(columns={"Symbol": "Code"})
                part["Market"] = "US"
                listings.append(part)
                print(f"미국 상장 종목 목록: {len(part)}개")

        except Exception as error:
            print(f"US 종목 목록 오류: {error}")

    if not listings:
        return pd.DataFrame(columns=["Code", "Name", "Market"])

    return (
        pd.concat(listings, ignore_index=True)
        .drop_duplicates(subset=["Code"])
    )


def get_stock_data(ticker, market, krx_today_df=None):
    safe_ticker = ticker.replace("^", "_").replace(".", "_")
    cache_file = CACHE_DIR / f"{market}_{safe_ticker}.csv"

    old_data = pd.DataFrame()
    if cache_file.exists():
        try:
            old_data = pd.read_csv(cache_file, index_col=0, parse_dates=True).sort_index()
        except Exception:
            old_data = pd.DataFrame()

    today_norm = pd.Timestamp.today().normalize()
    fetched_from_remote = False

    if not old_data.empty and old_data.index.max().normalize() >= today_norm:
        data = old_data.copy()
    else:
        fetched_from_remote = True
        if not old_data.empty:
            fetch_start = (old_data.index.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            fetch_start = datetime.strptime(START_DATE, "%Y%m%d").strftime("%Y-%m-%d")

        try:
            if market in ["KOSPI", "KOSDAQ"]:
                if stock is None:
                    new_data = pd.DataFrame()
                else:
                    raw_kr = None
                    for _ in range(2):
                        try:
                            raw_kr = stock.get_market_ohlcv_by_date(
                                fetch_start.replace("-", ""),
                                END_DATE,
                                ticker
                            )
                            break
                        except Exception:
                            raw_kr = None
                            time.sleep(0.05)

                    if raw_kr is not None and not raw_kr.empty:
                        new_data = raw_kr.rename(columns={
                            "시가": "Open",
                            "고가": "High",
                            "저가": "Low",
                            "종가": "Close",
                            "거래량": "Volume"
                        })
                        needed = ["Open", "High", "Low", "Close", "Volume"]
                        new_data = new_data[needed] if all(c in new_data.columns for c in needed) else pd.DataFrame()
                    else:
                        new_data = pd.DataFrame()
            else:
                end_date = datetime.now().strftime("%Y-%m-%d")
                new_data = yf.download(
                    ticker,
                    start=fetch_start,
                    end=end_date,
                    auto_adjust=False,
                    progress=False,
                    threads=False
                )
                if new_data is not None and not new_data.empty:
                    if isinstance(new_data.columns, pd.MultiIndex):
                        new_data.columns = new_data.columns.get_level_values(0)
                    needed = ["Open", "High", "Low", "Close", "Volume"]
                    new_data = new_data[needed].copy() if all(c in new_data.columns for c in needed) else pd.DataFrame()
                else:
                    new_data = pd.DataFrame()

            if new_data is not None and not new_data.empty:
                data = new_data if old_data.empty else pd.concat([old_data, new_data])
            else:
                data = old_data.copy()

        except Exception:
            return (old_data if not old_data.empty else None), fetched_from_remote

    if (
        market in ["KOSPI", "KOSDAQ"]
        and krx_today_df is not None
        and not krx_today_df.empty
    ):
        today_row = krx_today_df[krx_today_df["Ticker"] == ticker]
        if not today_row.empty:
            today_row = today_row.set_index("Date")[
                ["Open", "High", "Low", "Close", "Volume"]
            ]
            data = pd.concat([data, today_row])
            fetched_from_remote = True

    if data is None or data.empty:
        return None, fetched_from_remote

    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data[
        (data["Open"] > 0) &
        (data["Close"] > 0) &
        (data["High"] > 0) &
        (data["Low"] > 0)
    ]

    if fetched_from_remote:
        save_csv_safely(data, cache_file, index=True)

    return data, fetched_from_remote


# =========================================================
# 피처 생성
# =========================================================
def compute_indicator_columns(df, market):
    out = df.copy()
    out["Return_1"] = out["Close"].pct_change()
    out["Return_5"] = out["Close"].pct_change(5)
    out["Return_20"] = out["Close"].pct_change(20)
    out["Return_60"] = out["Close"].pct_change(60)

    for window in [5, 20, 60, 120]:
        out[f"MA{window}"] = out["Close"].rolling(window).mean()
        out[f"MA{window}_Ratio"] = out["Close"] / out[f"MA{window}"] - 1

    out["MA_Cross"] = out["MA5"] / out["MA20"] - 1
    out["Long_Trend"] = out["MA20"] / out["MA60"] - 1

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))

    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Diff"] = out["MACD"] - out["MACD_Signal"]

    out["Volatility_20"] = out["Return_1"].rolling(20).std()
    out["Volatility_60"] = out["Return_1"].rolling(60).std()

    vol_ma20 = out["Volume"].rolling(20).mean().replace(0, np.nan)
    out["Volume_Change"] = out["Volume"].replace(0, np.nan).pct_change()
    out["Volume_Ratio"] = out["Volume"] / vol_ma20
    out["Log_Volume"] = np.log1p(out["Volume"].clip(lower=0))

    out["Daily_Range"] = (out["High"] - out["Low"]) / out["Close"]
    out["Open_Close_Ratio"] = out["Close"] / out["Open"] - 1
    out["Market_Code"] = 1.0 if market == "US" else 0.0

    out["Target_Return"] = out["Open"].shift(-2) / out["Open"].shift(-1) - 1
    out["Target"] = (out["Target_Return"] > 0).astype(np.int8)

    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    out["Target_Return"] = out["Target_Return"].replace([np.inf, -np.inf], np.nan)
    return out


# =========================================================
# 역동적 종목 판별 및 역동성 점수 계산
# =========================================================
def evaluate_dynamism(latest_row, close_price, volume_price, market):
    vol_20 = float(latest_row["Volatility_20"])
    daily_range = float(latest_row["Daily_Range"])
    vol_ratio = float(latest_row["Volume_Ratio"])
    ret_5_abs = abs(float(latest_row["Return_5"]))
    ret_20_abs = abs(float(latest_row["Return_20"]))

    est_trading_value = float(close_price) * float(volume_price)
    min_value = MIN_US_TRADING_VALUE if market == "US" else MIN_KR_TRADING_VALUE

    dynamism_score = round(
        (vol_20 * 100.0)
        + (daily_range * 100.0)
        + (vol_ratio * 2.0)
        + (ret_5_abs * 50.0)
        + (ret_20_abs * 20.0),
        2
    )

    if not ENABLE_DYNAMIC_FILTER:
        return True, dynamism_score

    is_dynamic = (
        est_trading_value >= min_value
        and vol_20 >= MIN_VOLATILITY_20
        and daily_range >= MIN_DAILY_RANGE
        and vol_ratio >= MIN_VOLUME_RATIO
        and ret_5_abs >= MIN_ABS_RETURN_5
    )
    return is_dynamic, dynamism_score


# =========================================================
# 1단계 워커: 데이터 수집 + 피처 행렬(numpy) 추출
# =========================================================
def prepare_stock_dataset(row_tuple, krx_today_df):
    ticker = str(row_tuple.Code)
    name = row_tuple.Name
    market = row_tuple.Market

    fetched_from_remote = False
    try:
        data, fetched_from_remote = get_stock_data(ticker, market, krx_today_df)
        if fetched_from_remote and REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)

        if data is None or len(data) < 400:
            return None

        full_ind = compute_indicator_columns(data, market)
        valid_features = full_ind[FEATURE_COLS].dropna()
        if valid_features.empty:
            return None

        latest_date = valid_features.index[-1]
        latest_row = valid_features.loc[latest_date]
        close_val = float(data.loc[latest_date, "Close"])
        vol_val = float(data.loc[latest_date, "Volume"])

        is_dynamic, dynamism_score = evaluate_dynamism(
            latest_row=latest_row,
            close_price=close_val,
            volume_price=vol_val,
            market=market
        )
        if not is_dynamic:
            return None

        X_latest = valid_features.loc[[latest_date]].to_numpy(dtype=np.float32)

        trainable = full_ind.loc[
            (full_ind.index < latest_date)
        ].dropna(subset=FEATURE_COLS + ["Target_Return"])

        if len(trainable) < MIN_TRAIN_ROWS:
            return None

        if MAX_ROWS_PER_STOCK is not None and len(trainable) > MAX_ROWS_PER_STOCK:
            trainable = trainable.tail(MAX_ROWS_PER_STOCK)

        y_ret = np.clip(
            trainable["Target_Return"].to_numpy(dtype=np.float32),
            -0.5,
            0.5
        )

        return {
            "ticker": ticker,
            "name": name,
            "market": market,
            "latest_date": latest_date.strftime("%Y-%m-%d"),
            "close": close_val,
            "volatility_20": round(float(latest_row["Volatility_20"]), 4),
            "daily_range": round(float(latest_row["Daily_Range"]), 4),
            "volume_ratio": round(float(latest_row["Volume_Ratio"]), 2),
            "dynamism_score": dynamism_score,
            "X_train": trainable[FEATURE_COLS].to_numpy(dtype=np.float32),
            "y_class": trainable["Target"].to_numpy(dtype=np.int8),
            "y_return": y_ret,
            "X_latest": X_latest,
            "train_rows": len(trainable)
        }

    except Exception:
        if fetched_from_remote and REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)
        return None


# =========================================================
# 메인 분석 파이프라인 (병렬 수집 -> 통합 1회 학습 -> 일괄 예측)
# =========================================================
def run_analysis_pipeline(max_stocks=MAX_STOCKS):
    total_start = time.time()
    tickers = get_all_tickers()

    if tickers.empty:
        print("종목 목록을 가져오지 못했습니다.")
        return

    if max_stocks is not None:
        tickers = tickers.head(max_stocks)

    total = len(tickers)
    print(f"[1/3] 데이터 수집 및 피처 생성 시작: {total}개 종목 (워커 {MAX_WORKERS}개)")

    krx_today_df = fetch_krx_daily_snapshot(END_DATE)

    step1_start = time.time()
    prepared_items = []
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(prepare_stock_dataset, row, krx_today_df)
            for row in tickers.itertuples(index=False)
        ]
        for future in as_completed(futures):
            completed += 1
            item = future.result()
            if item is not None:
                prepared_items.append(item)
            if completed % 500 == 0 or completed == total:
                print(
                    f"  수집/전처리 진행: [{completed}/{total}] "
                    f"(역동적 유효 종목 {len(prepared_items)}개, {time.time() - step1_start:.1f}초 경과)"
                )

    if not prepared_items:
        print("조건에 맞는 역동적 유효 종목 데이터가 없습니다. 임계값을 낮춰 보세요.")
        return

    # ---------------------------------------------------------
    # 2단계: 전체 종목 학습 데이터 통합 후 모델 1세트 학습
    # ---------------------------------------------------------
    print(f"\n[2/3] 전체 {len(prepared_items)}개 종목 데이터 병합 및 통합 모델 학습 시작...")
    step2_start = time.time()

    X_train_all = np.vstack([item["X_train"] for item in prepared_items])
    y_class_all = np.concatenate([item["y_class"] for item in prepared_items])
    y_return_all = np.concatenate([item["y_return"] for item in prepared_items])

    print(f"  통합 학습 데이터 크기: {X_train_all.shape[0]:,}행 × {X_train_all.shape[1]}피처")

    clf = create_global_classifier()
    clf.fit(X_train_all, y_class_all)

    reg = create_global_regressor()
    reg.fit(X_train_all, y_return_all)

    del X_train_all, y_class_all, y_return_all
    print(f"  통합 모델 학습 완료! ({time.time() - step2_start:.1f}초 소요)")

    # ---------------------------------------------------------
    # 3단계: 전체 종목 최신 데이터 일괄 예측 (배치 추론)
    # ---------------------------------------------------------
    print(f"\n[3/3] {len(prepared_items)}개 종목 일괄 예측 수행 중...")
    step3_start = time.time()

    X_latest_all = np.vstack([item["X_latest"] for item in prepared_items])
    class_index = list(clf.classes_).index(1)
    up_probs = clf.predict_proba(X_latest_all)[:, class_index]
    expected_returns = np.clip(reg.predict(X_latest_all), -1.0, 1.0)

    records = []
    for item, up_prob, exp_ret in zip(prepared_items, up_probs, expected_returns):
        ticker = item["ticker"]
        up_prob = float(up_prob)
        down_prob = 1.0 - up_prob
        exp_ret = float(exp_ret)

        holding = ticker in HOLDINGS
        if holding and up_prob <= SELL_THRESHOLD:
            signal = "매도 검토"
        elif not holding and up_prob >= BUY_THRESHOLD:
            signal = "매수 검토"
        elif holding:
            signal = "보유"
        else:
            signal = "관망"

        records.append({
            "Ticker": ticker,
            "Name": item["name"],
            "Market": item["market"],
            "Date": item["latest_date"],
            "Close": item["close"],
            "Dynamism_Score": item["dynamism_score"],
            "Volatility_20": item["volatility_20"],
            "Daily_Range": item["daily_range"],
            "Volume_Ratio": item["volume_ratio"],
            "Up_Probability": round(up_prob, 4),
            "Down_Probability": round(down_prob, 4),
            "Expected_Return": round(exp_ret, 6),
            "Expected_Return_Pct": round(exp_ret * 100, 2),
            "Holding": holding,
            "Signal": signal,
            "Training_Data": item["train_rows"]
        })

    signals = pd.DataFrame(records).sort_values(
        ["Up_Probability", "Dynamism_Score"], ascending=[False, False]
    )
    save_csv_safely(signals, SIGNALS_FILE)

    print(f"  일괄 예측 완료! ({time.time() - step3_start:.2f}초 소요)")
    print(f"\n전체 파이프라인 완료! 총 소요시간: {time.time() - total_start:.1f}초")
    print("결과 파일:", SIGNALS_FILE.resolve())


# =========================================================
# GitHub 자동 업로드
# =========================================================
def git_auto_push():
    print("\nGitHub 결과 업로드 시작")
    try:
        subprocess.run(["git", "add", "multi_stock_results/results/"], check=True)
        today = datetime.now().strftime("%Y-%m-%d")
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", f"Auto-update stock analysis results (KR+US): {today}"],
            check=True
        )
        subprocess.run(["git", "push", "origin", "main"], check=True)
        print("GitHub 업로드 완료")
    except subprocess.CalledProcessError as error:
        print(f"GitHub 업로드 오류: {error}")


if __name__ == "__main__":
    run_analysis_pipeline()
    git_auto_push()