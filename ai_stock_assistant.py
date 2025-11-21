import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from bs4 import BeautifulSoup
from transformers import pipeline
from datetime import datetime, timedelta
from tabulate import tabulate

# weights and config
LOOKBACK_DAYS = 180
TECH_W = 0.40      # technical
SENT_W = 0.25      # news sentiment
FUND_W = 0.35      # fundamentals
CANDLE_W = 0.15    # candle pattern
RISK_THRESHOLDS = (0.3, 0.6)  # low / medium / high risk split


# ---------- price data ----------
def fetch_price(ticker: str) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=LOOKBACK_DAYS)
    print(f"Fetching daily data for {ticker}...")

    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=False,
            progress=False
        )
    except Exception as e:
        print(f"Error downloading data: {e}")
        return pd.DataFrame()

    # newer yfinance sometimes returns MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Close", "Open", "High", "Low", "Volume"}
    missing = required - set(df.columns)
    if missing:
        print(f"Missing required columns: {missing}")
        print("Actual columns:", list(df.columns))
        return pd.DataFrame()

    df = df.dropna().copy()
    return df


# ---------- indicators ----------
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]

    # moving averages & RSI
    out["MA5"] = ta.sma(close, 5)
    out["MA20"] = ta.sma(close, 20)
    out["MA60"] = ta.sma(close, 60)
    out["RSI"] = ta.rsi(close, length=14)

    # volatility & volume
    out["Ret"] = close.pct_change()
    out["VOL20_ANN"] = out["Ret"].rolling(20).std() * np.sqrt(252)
    out["VOL_RATIO"] = out["Volume"] / out["Volume"].rolling(20).mean()

    # MACD
    macd = ta.macd(close, fast=12, slow=26, signal=9)
    out["MACD"] = macd["MACD_12_26_9"]
    out["MACD_SIGNAL"] = macd["MACDs_12_26_9"]
    out["MACD_HIST"] = macd["MACDh_12_26_9"]

    # OBV
    out["OBV"] = ta.obv(close, out["Volume"])

    return out.dropna()


# ---------- chart ----------
def generate_chart(df: pd.DataFrame, ticker: str):
    try:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, 8), sharex=True,
            gridspec_kw={'height_ratios': [3, 1]}
        )
        fig.suptitle(
            f"{ticker} Stock Trend Analysis (Last {LOOKBACK_DAYS} Days)",
            fontsize=14, fontweight="bold"
        )

        ax1.plot(df.index, df["Close"], label="Close", linewidth=1.5)
        ax1.plot(df.index, df["MA5"], label="MA5", linestyle="--")
        ax1.plot(df.index, df["MA20"], label="MA20", linestyle="--")
        ax1.plot(df.index, df["MA60"], label="MA60", linestyle="--")
        ax1.set_ylabel("Price ($)")
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

        ax2.plot(df.index, df["RSI"], label="RSI(14)")
        ax2.axhline(70, linestyle="--", linewidth=1)
        ax2.axhline(30, linestyle="--", linewidth=1)
        ax2.fill_between(df.index, 70, 30, alpha=0.1)
        ax2.set_ylabel("RSI")
        ax2.legend()
        ax2.grid(alpha=0.3)

        filename = f"{ticker}_report.png"
        plt.tight_layout()
        plt.savefig(filename, dpi=200)
        plt.close(fig)

        summary = explain_chart(df, ticker, filename)
        return filename, summary

    except Exception as e:
        print(f"Failed to generate chart: {e}")
        return None, None


# ---------- chart summary ----------
def explain_chart(df: pd.DataFrame, ticker: str, filename: str) -> str:
    latest = df.iloc[-1]
    parts = []

    # trend
    if latest["MA5"] > latest["MA20"] > latest["MA60"]:
        parts.append("Short, mid, and long MAs are in a bullish order. Trend is relatively strong.")
    elif latest["MA5"] < latest["MA20"] < latest["MA60"]:
        parts.append("Moving averages are in a bearish order. Trend is relatively weak.")
    else:
        parts.append("Moving averages are mixed. Trend looks more sideways.")

    # RSI
    if latest["RSI"] > 70:
        parts.append("RSI is above 70, so there may be short-term overbought risk.")
    elif latest["RSI"] < 30:
        parts.append("RSI is below 30, so there may be room for a rebound from oversold levels.")
    else:
        parts.append("RSI is in a neutral zone. Market sentiment looks balanced.")

    # volume
    vol_ratio = latest["VOL_RATIO"]
    if vol_ratio > 1.5:
        parts.append("Trading volume is clearly above its recent average.")
    elif vol_ratio < 0.8:
        parts.append("Trading volume is relatively quiet.")

    summary = f"Chart summary for {ticker}_report.png: " + " ".join(parts)
    return summary


# ---------- candle patterns ----------
def candle_pattern_score(df: pd.DataFrame) -> tuple[float, str]:
    """Score recent candles (0~1) and return a short description."""
    try:
        recent = df.tail(5).copy()
        score = 0.0
        notes = []

        for i in range(len(recent)):
            row = recent.iloc[i]
            body = abs(row["Close"] - row["Open"])
            upper = row["High"] - max(row["Close"], row["Open"])
            lower = min(row["Close"], row["Open"]) - row["Low"]

            # green / red candle
            if row["Close"] > row["Open"]:
                score += 1
            else:
                score -= 1

            # long lower shadow (support)
            if lower > body * 1.5:
                notes.append("Long lower shadow shows clear buying support.")
                score += 0.5

            # long upper shadow (pressure)
            if upper > body * 1.5:
                notes.append("Long upper shadow suggests short-term selling pressure.")
                score -= 0.5

            # doji (indecision)
            if body < (row["High"] - row["Low"]) * 0.1:
                notes.append("Doji candle appears, market is indecisive.")

        trend_score = np.clip((score + 5) / 10, 0, 1)

        if trend_score > 0.65:
            trend_desc = "Candle patterns lean bullish with stronger short-term upside momentum."
        elif trend_score < 0.35:
            trend_desc = "Candle patterns lean bearish with some downside pressure."
        else:
            trend_desc = "Candle patterns look neutral and choppy."

        summary = trend_desc + " " + " ".join(set(notes))
        return trend_score, summary

    except Exception as e:
        return 0.5, f"Candle pattern analysis failed: {e}"


# ---------- technical score ----------
def technical_score(row: pd.Series) -> float:
    trend = 1.0 if row["MA5"] > row["MA20"] > row["MA60"] else 0.0

    rsi = row["RSI"]
    if 45 <= rsi <= 65:
        rsi_s = 1.0
    elif 35 <= rsi < 45 or 65 < rsi <= 75:
        rsi_s = 0.6
    else:
        rsi_s = 0.2

    ma_stack = 1.0 if (row["MA5"] > row["MA20"] and row["MA20"] > row["MA60"]) else 0.0

    momentum = 1.0 if (row["MACD_HIST"] > 0 and row["MACD"] > row["MACD_SIGNAL"]) else 0.4

    score = 0.30 * trend + 0.20 * rsi_s + 0.20 * ma_stack + 0.30 * momentum
    return float(score)


# ---------- risk score ----------
def risk_score(row: pd.Series, df: pd.DataFrame) -> float:
    # RSI overheat
    rsi_r = 1.0 if row["RSI"] >= 70 else (0.6 if row["RSI"] >= 65 else 0.2)

    # normalized volatility
    vol_norm = (row["VOL20_ANN"] - df["VOL20_ANN"].quantile(0.1)) / (
        df["VOL20_ANN"].quantile(0.9) - df["VOL20_ANN"].quantile(0.1) + 1e-9
    )
    vol_norm = float(np.clip(vol_norm, 0, 1))

    # volume spike
    vol_ratio_r = float(np.clip((row["VOL_RATIO"] - 1.0) / 2.0, 0, 1))

    # below MA20
    below_ma20 = 1.0 if row["Close"] < row["MA20"] else 0.0

    # OBV slope adjustment (last 10 days)
    obv = df["OBV"].tail(10).values
    x = np.arange(len(obv))
    slope = 0.0
    if len(obv) >= 2:
        slope = float(np.polyfit(x, obv, 1)[0])

    # slope > 0 lowers risk a bit, < 0 increases risk a bit
    obv_adj = -0.1 if slope > 0 else (0.1 if slope < 0 else 0.0)

    risk = 0.35 * rsi_r + 0.35 * vol_norm + 0.20 * vol_ratio_r + 0.10 * below_ma20
    risk = float(np.clip(risk + obv_adj, 0, 1))
    return risk


# ---------- decision ----------
def make_decision(tech_s: float, sent_s: float, fund_s: float, candle_s: float, risk_s: float):
    total_w = TECH_W + SENT_W + FUND_W + CANDLE_W
    buy_raw = TECH_W * tech_s + SENT_W * sent_s + FUND_W * fund_s + CANDLE_W * candle_s
    buy_score = buy_raw / total_w

    if risk_s < RISK_THRESHOLDS[0]:
        risk_level = "Low"
    elif risk_s < RISK_THRESHOLDS[1]:
        risk_level = "Medium"
    else:
        risk_level = "High"

    if buy_score >= 0.65 and risk_s < 0.6:
        action = "Recommendation: consider a light long position."
    elif 0.45 <= buy_score < 0.65:
        action = "Recommendation: hold and wait for clearer signals."
    else:
        action = "Recommendation: avoid buying for now."

    return float(buy_score), risk_level, action


# ---------- news sentiment ----------
def sentiment_score(ticker: str) -> float:
    """Fetch news from Google/Yahoo and score sentiment (0~1)."""
    try:
        titles: list[str] = []

        # Google News RSS
        try:
            url = f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(url, timeout=10)
            soup = BeautifulSoup(resp.text, "xml")
            titles = [item.title.text for item in soup.find_all("item")][:5]
        except Exception as e:
            print(f"Google News fetch failed: {e}")

        # Yahoo Finance fallback
        if not titles:
            try:
                yahoo_url = f"https://query2.finance.yahoo.com/v1/finance/search?q={ticker}&newsCount=5"
                headers = {"User-Agent": "Mozilla/5.0"}
                data = requests.get(yahoo_url, headers=headers, timeout=10).json()
                if "news" in data:
                    titles = [n["title"] for n in data["news"]][:5]
            except Exception as e:
                print(f"Yahoo Finance news fetch failed: {e}")

        if not titles:
            print("No recent headlines found. Using neutral score 0.5.")
            return 0.5

        print(f"Found {len(titles)} news headlines:")
        for t in titles:
            print(" •", t)

        nlp = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        results = nlp(titles)

        total = 0.0
        for r in results:
            if r["label"] == "positive":
                total += 1.0
            elif r["label"] == "neutral":
                total += 0.5
            else:
                total += 0.0

        score = total / len(results)
        print(f"Average sentiment score: {score:.2f}")

        global last_news_summary
        last_news_summary = summarize_news(titles)

        return score

    except Exception as e:
        print(f"News sentiment analysis failed: {e}")
        return 0.5


# ---------- news summary ----------
def summarize_news(titles: list[str]) -> str:
    """Generate a short English summary of recent headlines."""
    try:
        if not titles:
            return "No recent related news."

        text = " ".join(titles)

        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        summary = summarizer(text, max_length=60, min_length=25, do_sample=False)
        eng_summary = summary[0]["summary_text"].strip()

        return eng_summary
    except Exception as e:
        return f"Failed to generate news summary: {e}"


# ---------- valuation ----------
def valuation_check(ticker: str) -> tuple[float, str]:
    """
    Return (pe_score, text).
    Higher pe_score means cheaper valuation [0, 1], based on trailing PE.
    """
    try:
        tk = yf.Ticker(ticker)
        pe = None
        if hasattr(tk, "fast_info") and "trailing_pe" in tk.fast_info and tk.fast_info["trailing_pe"]:
            pe = float(tk.fast_info["trailing_pe"])
        else:
            info = tk.get_info() if hasattr(tk, "get_info") else {}
            pe = float(info.get("trailingPE")) if info and info.get("trailingPE") else None
    except Exception:
        pe = None

    if pe is None or pe <= 0 or np.isnan(pe):
        return 0.5, "Valuation: missing valid PE data. Treating as neutral."

    if pe < 15:
        verdict = f"Valuation: PE≈{pe:.1f} (looks relatively cheap/value range)."
        pe_score = 1.0
    elif pe < 30:
        verdict = f"Valuation: PE≈{pe:.1f} (roughly fair)."
        pe_score = 0.8
    elif pe < 60:
        verdict = f"Valuation: PE≈{pe:.1f} (growth premium)."
        pe_score = 0.5
    else:
        verdict = f"Valuation: PE≈{pe:.1f} (expensive/high valuation)."
        pe_score = 0.2

    return float(pe_score), verdict


# ---------- fundamentals ----------
def fundamental_score(ticker: str, latest_close: float) -> tuple[float, str]:
    """Return (fundamental score, valuation comment)."""
    try:
        tk = yf.Ticker(ticker)
        fin = tk.financials
        bs = tk.balance_sheet

        if fin.empty or bs.empty:
            pe_score, verdict = valuation_check(ticker)
            print(f"{ticker}: could not fetch full financials, using valuation only.")
            score = 0.5 * pe_score + 0.5 * 0.5
            print(f"{ticker} fundamental score: {score:.2f} (valuation:{pe_score:.2f} financials:0.50)")
            return float(score), verdict

        # profitability
        revenue = fin.loc["Total Revenue"].iloc[0] if "Total Revenue" in fin.index else np.nan
        net_income = fin.loc["Net Income"].iloc[0] if "Net Income" in fin.index else np.nan
        if pd.notna(revenue) and revenue > 0 and pd.notna(net_income):
            profit_margin = net_income / revenue
        else:
            profit_margin = 0
        profit_score = float(np.clip(profit_margin * 10, 0, 1))

        # leverage
        total_assets = bs.loc["Total Assets"].iloc[0] if "Total Assets" in bs.index else np.nan
        total_debt = bs.loc["Total Debt"].iloc[0] if "Total Debt" in bs.index else 0
        debt_ratio = (total_debt / total_assets) if (pd.notna(total_assets) and total_assets > 0) else 0
        debt_score = float(np.clip(1 - debt_ratio * 2, 0, 1))

        # growth (two most recent revenue points)
        revs = fin.loc["Total Revenue"].dropna().values if "Total Revenue" in fin.index else []
        if len(revs) >= 2 and revs[1] != 0:
            growth = (revs[0] - revs[1]) / revs[1]
            growth_score = float(np.clip(growth * 2, 0, 1))
        else:
            growth_score = 0.5

        # valuation
        pe_score, verdict = valuation_check(ticker)

        # combine with valuation
        score = 0.35 * profit_score + 0.25 * growth_score + 0.20 * debt_score + 0.20 * pe_score

        print(
            f"{ticker} fundamental score: {score:.2f} "
            f"(profit:{profit_score:.2f} growth:{growth_score:.2f} "
            f"debt:{debt_score:.2f} valuation:{pe_score:.2f})"
        )
        return float(score), verdict

    except Exception as e:
        print(f"Fundamental analysis failed: {e}")
        pe_score, verdict = valuation_check(ticker)
        score = 0.5 * pe_score + 0.5 * 0.5
        return float(score), verdict


# ---------- main pipeline ----------
def run(ticker: str):
    df = fetch_price(ticker)
    if df is None or df.empty:
        print(f"No valid price data for {ticker}.")
        return

    df = compute_indicators(df)
    if df is None or df.empty:
        print(f"Indicator calculation failed. {ticker} data may be incomplete.")
        return

    latest_row = df.iloc[-1]
    sent_score = sentiment_score(ticker)
    fund_score, valuation_text = fundamental_score(ticker, latest_close=latest_row["Close"])

    tech_s = technical_score(latest_row)
    risk_s = risk_score(latest_row, df)
    candle_s, candle_text = candle_pattern_score(df)
    buy_score, risk_level, action = make_decision(tech_s, sent_score, fund_score, candle_s, risk_s)

    table = [
        ["Close", f"{latest_row['Close']:.2f}"],
        ["MA5/20/60", f"{latest_row['MA5']:.2f} / {latest_row['MA20']:.2f} / {latest_row['MA60']:.2f}"],
        ["RSI(14)", f"{latest_row['RSI']:.1f}"],
        ["20d Ann. Vol", f"{latest_row['VOL20_ANN']:.1%}"],
        ["Volume vs 20d avg", f"{latest_row['VOL_RATIO']:.2f}x"],
        ["Technical score", f"{tech_s:.2f}"],
        ["Sentiment score", f"{sent_score:.2f}"],
        ["Fundamental score", f"{fund_score:.2f}"],
        ["Candle score", f"{candle_s:.2f}"],
    ]

    print("\n==============================")
    print(f"AI stock brief: {ticker}  (last {LOOKBACK_DAYS} days)")
    print("==============================\n")
    print(tabulate(table, headers=["Metric", "Value"], tablefmt="github"))

    print("\n-- Valuation --")
    print("•", valuation_text)

    print("\n-- Risk --")
    print(f"Risk score: {risk_s:.2f}  → Risk level: {risk_level}")
    if latest_row["RSI"] >= 70:
        print("• RSI looks overheated. Short-term pullback risk is higher.")
    if latest_row["VOL_RATIO"] >= 2.0:
        print("• Volume is notably higher than usual. Watch for disagreement or big players moving.")
    if latest_row["Close"] < latest_row["MA20"]:
        print("• Close is below MA20. Be more cautious.")

    print("\n-- Decision --")
    print(f"Overall buy score: {buy_score:.2f}")
    print(action)

    print("\n-- Candle patterns --")
    print(f"Candle trend score: {candle_s:.2f}")
    print(candle_text)

    if 'last_news_summary' in globals():
        print("\n-- News summary --")
        print(last_news_summary)

    # chart report
    fname, chart_summary = generate_chart(df, ticker)
    if chart_summary:
        print("\n-- Chart report --")
        print(f"Chart saved to: {fname}")
        print(chart_summary)


# ---------- entry point ----------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ai_stock_assistant.py TSLA")
        sys.exit(0)
    run(sys.argv[1].upper())