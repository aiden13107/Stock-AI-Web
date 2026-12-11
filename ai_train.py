import os
import re
import time
import warnings
import subprocess
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE)

warnings.filterwarnings("ignore")

# =========================================================
# 설정 (분봉 + 역동성 필터)
# =========================================================
INTERVAL = "15m"          # 분봉 주기: "1m", "5m", "15m", "30m", "60m"
INTRADAY_PERIOD = "30d"  # 분봉 조회 기간 (보통 최대 60d 이내 권장)

BUY_THRESHOLD = 0.55
SELL_THRESHOLD = 0.45

MIN_TRAIN_ROWS = 200
MAX_ROWS_PER_STOCK = 2000

# "밋밋하지 않고 역동적인 그래프" 판별 기준
MIN_AVG_RANGE_PCT = 0.0035  # 평균 봉 고저폭 >= 0.35%
MIN_RETURN_STD = 0.0025     # 분봉 수익률 표준편차 >= 0.25%
MIN_MAX_VOL_RATIO = 2.5     # 최근 구간 최대 거래량 / 20봉 평균 거래량 >= 2.5배

MAX_STOCKS = None            # 15분 주기 안정 실행을 위해 권장 (전체는 None)
MAX_WORKERS = 4
REQUEST_DELAY = 0.1
HOLDINGS = set()

BASE_DIR = PROJECT_DIR / "intraday_dynamic_results"
CACHE_DIR = BASE_DIR / f"cache_{INTERVAL}"
OUTPUT_DIR = BASE_DIR / "results"

for folder in (CACHE_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

SIGNALS_FILE = OUTPUT_DIR / f"latest_signals_{INTERVAL}.csv"

FEATURE_COLS = [
    "Return_1", "Return_3", "Return_6", "Return_12",
    "MA5_Ratio", "MA20_Ratio", "MA60_Ratio",
    "MA_Cross", "Trend_20_60",
    "RSI", "MACD_Diff",
    "Volatility_20", "Volatility_60",
    "Volume_Change", "Volume_Ratio", "Log_Volume",
    "Bar_Range", "Body_Ratio", "Dynamic_Score"
]


# =========================================================
# 모델 생성
# =========================================================
def create_classifier():
    return HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=42
    )


def create_regressor():
    return HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=80,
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
# 종목 목록 조회 (미국 NASDAQ/NYSE 일반 보통주 중심)
# =========================================================
def is_clean_common_ticker(symbol):
    if not symbol or not re.match(r"^[A-Z]{1,5}$", symbol):
        return False
    # NASDAQ 5자리 접미사 중 워런트(W), 유닛(U), 권리(R), 우선주/기타(P, Q, Z) 제외
    if len(symbol) == 5 and symbol[-1] in {"W", "U", "R", "P", "Q", "Z"}:
        return False
    return True


def get_us_tickers():
    priority_tickers = [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD",
        "PLTR", "COIN", "MSTR", "SMCI", "ARM", "NFLX", "INTC", "SOFI",
        "AVGO", "MU", "QCOM", "MRVL", "LLY", "JPM", "BAC", "XOM", "COST"
    ]

    urls = [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "|", "Symbol", "Security Name"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "|", "ACT Symbol", "Security Name"),
    ]
    frames = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for url, sep, sym_col, name_col in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            lines = [
                line for line in resp.text.splitlines()
                if line and not line.startswith("File Creation Time")
            ]
            if not lines:
                continue
            df = pd.read_csv(StringIO("\n".join(lines)), sep=sep)
            if sym_col not in df.columns:
                continue
            if "Test Issue" in df.columns:
                df = df[df["Test Issue"].astype(str).str.strip() != "Y"]

            part = pd.DataFrame({
                "Code": df[sym_col].astype(str).str.strip().str.upper(),
                "Name": df[name_col].astype(str).str.strip() if name_col in df.columns else df[sym_col].astype(str).str.strip(),
                "Market": "US"
            })
            part = part[part["Code"].apply(is_clean_common_ticker)]
            frames.append(part)
        except Exception as error:
            print(f"종목 목록 소스 조회 실패 ({url}): {error}")

    if frames:
        merged = pd.concat(frames, ignore_index=True).dropna(subset=["Code"])
        merged = merged.drop_duplicates(subset=["Code"]).reset_index(drop=True)

        # 주요 종목을 앞쪽에 배치해 MAX_STOCKS 제한 시에도 우선 포함되도록 정렬
        rank_map = {t: idx for idx, t in enumerate(priority_tickers)}
        merged["_prio"] = merged["Code"].map(lambda c: rank_map.get(c, len(priority_tickers)))
        merged = merged.sort_values(["_prio", "Code"]).drop(columns=["_prio"]).reset_index(drop=True)

        if not merged.empty:
            return merged

    return pd.DataFrame({"Code": priority_tickers, "Name": priority_tickers, "Market": "US"})


# =========================================================
# 분봉 데이터 수집 및 캐싱
# =========================================================
def get_intraday_data(ticker):
    safe_ticker = ticker.replace("^", "_").replace(".", "_")
    cache_file = CACHE_DIR / f"US_{safe_ticker}_{INTERVAL}.csv"

    old_data = pd.DataFrame()
    if cache_file.exists():
        try:
            old_data = pd.read_csv(cache_file, index_col=0, parse_dates=True).sort_index()
        except Exception:
            old_data = pd.DataFrame()

    fetched_from_remote = False
    if not old_data.empty:
        last_ts = pd.Timestamp(old_data.index.max())
        if last_ts.tzinfo is not None:
            now_ts = pd.Timestamp.now(tz=last_ts.tzinfo)
        else:
            now_ts = pd.Timestamp.now()
        if (now_ts - last_ts).total_seconds() < 900:
            return old_data, False

    fetched_from_remote = True
    try:
        df = yf.download(
            ticker,
            period=INTRADAY_PERIOD,
            interval=INTERVAL,
            auto_adjust=False,
            progress=False,
            threads=False
        )
        if df is None or df.empty:
            return (old_data if not old_data.empty else None), fetched_from_remote

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df[
            (df["Open"] > 0) &
            (df["Close"] > 0) &
            (df["High"] > 0) &
            (df["Low"] > 0)
        ]

        if df.empty:
            return (old_data if not old_data.empty else None), fetched_from_remote

        merged = df if old_data.empty else pd.concat([old_data, df])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        save_csv_safely(merged, cache_file, index=True)
        return merged, fetched_from_remote

    except Exception:
        return (old_data if not old_data.empty else None), fetched_from_remote


# =========================================================
# 분봉 피처 및 역동성 계산
# =========================================================
def compute_intraday_features(df):
    out = df.copy()
    out["Return_1"] = out["Close"].pct_change()
    out["Return_3"] = out["Close"].pct_change(3)
    out["Return_6"] = out["Close"].pct_change(6)
    out["Return_12"] = out["Close"].pct_change(12)

    for w in [5, 20, 60]:
        ma = out["Close"].rolling(w).mean()
        out[f"MA{w}_Ratio"] = out["Close"] / ma.replace(0, np.nan) - 1

    ma5 = out["Close"].rolling(5).mean()
    ma20 = out["Close"].rolling(20).mean()
    ma60 = out["Close"].rolling(60).mean()
    out["MA_Cross"] = ma5 / ma20.replace(0, np.nan) - 1
    out["Trend_20_60"] = ma20 / ma60.replace(0, np.nan) - 1

    delta = out["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))

    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["MACD_Diff"] = macd - macd_sig

    out["Volatility_20"] = out["Return_1"].rolling(20).std()
    out["Volatility_60"] = out["Return_1"].rolling(60).std()

    vol_ma20 = out["Volume"].rolling(20).mean().replace(0, np.nan)
    out["Volume_Change"] = out["Volume"].replace(0, np.nan).pct_change()
    out["Volume_Ratio"] = out["Volume"] / vol_ma20
    out["Log_Volume"] = np.log1p(out["Volume"].clip(lower=0))

    out["Bar_Range"] = (out["High"] - out["Low"]) / out["Close"].replace(0, np.nan)
    out["Body_Ratio"] = (out["Close"] - out["Open"]) / (out["High"] - out["Low"]).replace(0, np.nan)

    out["Dynamic_Score"] = (
        out["Bar_Range"].fillna(0) * out["Volume_Ratio"].fillna(1).clip(0, 10)
    ).rolling(12).mean()

    out["Target_Return"] = out["Close"].shift(-3) / out["Close"].shift(-1) - 1
    out["Target"] = (out["Target_Return"] > 0).astype(np.int8)

    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    out["Target_Return"] = out["Target_Return"].replace([np.inf, -np.inf], np.nan)
    return out


def is_dynamic_enough(ind_df):
    recent = ind_df.tail(120)
    avg_range = recent["Bar_Range"].mean()
    ret_std = recent["Return_1"].std()
    max_vol_ratio = recent["Volume_Ratio"].max()

    if pd.isna(avg_range) or pd.isna(ret_std) or pd.isna(max_vol_ratio):
        return False, 0.0

    passed = (
        avg_range >= MIN_AVG_RANGE_PCT and
        ret_std >= MIN_RETURN_STD and
        max_vol_ratio >= MIN_MAX_VOL_RATIO
    )
    score = float(avg_range * 1000 + ret_std * 1000 + min(max_vol_ratio, 10.0))
    return passed, score


# =========================================================
# 종목 전처리 워커
# =========================================================
def prepare_dynamic_stock(row_tuple):
    ticker = str(row_tuple.Code)
    name = row_tuple.Name
    market = row_tuple.Market

    fetched = False
    try:
        data, fetched = get_intraday_data(ticker)
        if fetched and REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)

        if data is None or len(data) < 250:
            return None

        ind = compute_intraday_features(data)
        passed, dyn_score = is_dynamic_enough(ind)
        if not passed:
            return None

        valid_latest = ind[FEATURE_COLS].dropna()
        if valid_latest.empty:
            return None

        latest_ts = valid_latest.index[-1]
        X_latest = valid_latest.loc[[latest_ts]].to_numpy(dtype=np.float32)

        trainable = ind.loc[ind.index < latest_ts].dropna(subset=FEATURE_COLS + ["Target_Return"])
        if len(trainable) < MIN_TRAIN_ROWS:
            return None

        if len(trainable) > MAX_ROWS_PER_STOCK:
            trainable = trainable.tail(MAX_ROWS_PER_STOCK)

        y_ret = np.clip(trainable["Target_Return"].to_numpy(dtype=np.float32), -0.25, 0.25)

        return {
            "ticker": ticker,
            "name": name,
            "market": market,
            "datetime": str(latest_ts),
            "close": float(data.loc[latest_ts, "Close"]),
            "dynamic_score": round(dyn_score, 4),
            "X_train": trainable[FEATURE_COLS].to_numpy(dtype=np.float32),
            "y_class": trainable["Target"].to_numpy(dtype=np.int8),
            "y_return": y_ret,
            "X_latest": X_latest,
            "train_rows": len(trainable)
        }

    except Exception:
        if fetched and REQUEST_DELAY > 0:
            time.sleep(REQUEST_DELAY)
        return None


# =========================================================
# 메인 파이프라인
# =========================================================
def run_analysis_pipeline(max_stocks=MAX_STOCKS):
    start_all = time.time()
    tickers = get_us_tickers()
    if tickers.empty:
        print("종목 목록을 가져오지 못했습니다.")
        return

    if max_stocks is not None:
        tickers = tickers.head(max_stocks)

    total = len(tickers)
    print(f"[1/3] {INTERVAL} 분봉 수집 및 역동적 종목 필터링 시작 ({total}개 대상, 워커 {MAX_WORKERS})")

    items = []
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(prepare_dynamic_stock, r) for r in tickers.itertuples(index=False)]
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            if res is not None:
                items.append(res)
            if done % 100 == 0 or done == total:
                print(f"  진행: [{done}/{total}] | 선정된 역동적 종목: {len(items)}개 ({time.time() - start_all:.1f}초)")

    if not items:
        print("역동성 기준을 통과한 종목이 없습니다. 기준값(MIN_AVG_RANGE_PCT 등)을 낮춰보세요.")
        return

    print(f"\n[2/3] {len(items)}개 역동적 종목 데이터 병합 및 통합 모델 학습...")
    X_train_all = np.vstack([x["X_train"] for x in items])
    y_class_all = np.concatenate([x["y_class"] for x in items])
    y_return_all = np.concatenate([x["y_return"] for x in items])

    clf = create_classifier()
    clf.fit(X_train_all, y_class_all)

    reg = create_regressor()
    reg.fit(X_train_all, y_return_all)

    del X_train_all, y_class_all, y_return_all

    print(f"[3/3] {len(items)}개 종목 일괄 예측...")
    X_latest_all = np.vstack([x["X_latest"] for x in items])
    idx_up = list(clf.classes_).index(1)
    probs = clf.predict_proba(X_latest_all)[:, idx_up]
    exp_rets = np.clip(reg.predict(X_latest_all), -0.5, 0.5)

    rows = []
    for item, p, r in zip(items, probs, exp_rets):
        p = float(p)
        r = float(r)
        holding = item["ticker"] in HOLDINGS

        if holding and p <= SELL_THRESHOLD:
            signal = "매도 검토"
        elif not holding and p >= BUY_THRESHOLD:
            signal = "매수 검토"
        elif holding:
            signal = "보유"
        else:
            signal = "관망"

        rows.append({
            "Ticker": item["ticker"],
            "Name": item["name"],
            "Market": item["market"],
            "Datetime": item["datetime"],
            "Close": item["close"],
            "Dynamic_Score": item["dynamic_score"],
            "Up_Probability": round(p, 4),
            "Down_Probability": round(1.0 - p, 4),
            "Expected_Return_Pct": round(r * 100, 2),
            "Holding": holding,
            "Signal": signal,
            "Training_Data": item["train_rows"]
        })

    out_df = pd.DataFrame(rows).sort_values(["Dynamic_Score", "Up_Probability"], ascending=False)
    save_csv_safely(out_df, SIGNALS_FILE)

    print(f"\n완료! 총 소요시간: {time.time() - start_all:.1f}초")
    print(f"저장 파일: {SIGNALS_FILE.resolve()}")


def git_auto_push():
    print("\nGitHub 결과 업로드 시작")
    try:
        subprocess.run(["git", "add", "intraday_dynamic_results/results/"], check=True)
        today = datetime.now().strftime("%Y-%m-%d %H:%M")
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", f"Auto-update {INTERVAL} dynamic signals: {today}"],
            check=True
        )
        subprocess.run(["git", "push", "origin", "main"], check=True)
        print("GitHub 업로드 완료")
    except subprocess.CalledProcessError as error:
        print(f"GitHub 업로드 오류: {error}")


if __name__ == "__main__":
    run_analysis_pipeline()
    if os.getenv("GITHUB_ACTIONS") != "true":
        git_auto_push()