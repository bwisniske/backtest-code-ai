
"""
backtest_strategy_lab.py
========================
A small, modular backtesting "lab" for testing simple, common technical strategies
without turning into a quant science project.

Design goals
- Simple, readable, hackable
- Strategy-agnostic: add new strategies in one function
- Robust-ish defaults (trend filter + risk controls)
- Outputs: performance summary + trades CSV + equity curve CSV

DISCLAIMER
This is a toy backtester (no bid/ask modeling, partial fills, corporate actions nuance, etc).
Use it for *screening ideas*, not as proof of future performance.
"""

from __future__ import annotations
from datetime import datetime


import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import itertools



# ----------------------------
# Data loading
# ----------------------------

def load_data_yfinance(ticker: str, start: str, end: Optional[str] = None, auto_adjust: bool = True) -> pd.DataFrame:
    """
    Loads OHLCV via yfinance. Requires: pip install yfinance
    Normalizes yfinance output so df columns are single-level: Open/High/Low/Close/Volume.
    """
    try:
        import yfinance as yf
    except ImportError as e:
        raise SystemExit("yfinance not installed. Run: pip install yfinance") from e

    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        group_by="column",   # helps keep OHLCV grouped as columns
        progress=False
    )

    if df is None or df.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker / dates.")

    # --- normalize MultiIndex columns (Field, Ticker) or (Ticker, Field) ---
    if isinstance(df.columns, pd.MultiIndex):
        t = str(ticker).upper().strip()
        lvl0 = [str(x).upper() for x in df.columns.get_level_values(0)]
        lvl1 = [str(x).upper() for x in df.columns.get_level_values(1)]

        # If ticker is in level 1: ('Close','CCL') -> slice level 1
        if t in set(lvl1):
            df = df.xs(t, axis=1, level=1, drop_level=True)
        # If ticker is in level 0: ('CCL','Close') -> slice level 0
        elif t in set(lvl0):
            df = df.xs(t, axis=1, level=0, drop_level=True)
        else:
            # fallback: keep the level that looks like OHLCV fields
            fields = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
            if any(str(x) in fields for x in df.columns.get_level_values(0)):
                df.columns = df.columns.get_level_values(0)
            else:
                df.columns = df.columns.get_level_values(1)

    # Ensure standard column names
    df.columns = [str(c).title() for c in df.columns]

    # Standardize datetime index
    df = df.reset_index().rename(columns={"Date": "Datetime"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.set_index("Datetime").sort_index()

    # Only keep required fields
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def load_data_csv(path: str) -> pd.DataFrame:
    """
    Load OHLCV from a CSV. Expected columns (case-insensitive):
      Date/Datetime, Open, High, Low, Close, Volume
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("datetime") or cols.get("date")
    if not date_col:
        raise ValueError("CSV must include a Date or Datetime column.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "Datetime"})
    df = df.set_index("Datetime").sort_index()

    # Normalize column names
    def col(name: str) -> str:
        key = name.lower()
        for c in df.columns:
            if c.lower() == key:
                return c
        raise ValueError(f"CSV missing required column: {name}")

    out = df[[col("open"), col("high"), col("low"), col("close"), col("volume")]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    return out.dropna()


# ----------------------------
# Indicators (common + useful)
# ----------------------------

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        (df["High"] - df["Low"]).abs(),
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr

def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).rolling(n).mean()


# ----------------------------
# Strategy definitions
# ----------------------------
# Signal convention:
#   +1 = enter long (at next open)
#    0 = hold/do nothing
#   -1 = exit long (at next open)

def strategy_mean_reversion_ma(df: pd.DataFrame, params: Dict) -> pd.Series:
    """
    Buy when price is X% below MA (mean reversion) AND passes trend filter (optional).
    Exit when price reverts back to MA band.
    """
    ma_len = int(params.get("ma_len", 200))
    buy_dev = float(params.get("buy_dev", -0.12))   # -12% below MA
    sell_dev = float(params.get("sell_dev", -0.02)) # exit when within -2% of MA
    use_trend = bool(params.get("trend_filter", True))
    trend_len = int(params.get("trend_len", 200))

    ma = sma(df["Close"], ma_len)
    dev = df["Close"] / ma - 1.0

    if use_trend:
        trend = sma(df["Close"], trend_len)
        trend_ok = df["Close"] >= trend
    else:
        trend_ok = pd.Series(True, index=df.index)

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[(dev <= buy_dev) & trend_ok] = 1
    sig[(dev >= sell_dev)] = -1
    return sig


def strategy_rsi_reversion(df: pd.DataFrame, params: Dict) -> pd.Series:
    """
    Buy RSI washouts, sell on normalization.
    """
    rsi_len = int(params.get("rsi_len", 14))
    buy_rsi = float(params.get("buy_rsi", 25.0))
    sell_rsi = float(params.get("sell_rsi", 50.0))
    use_trend = bool(params.get("trend_filter", True))
    trend_len = int(params.get("trend_len", 200))

    r = rsi(df["Close"], rsi_len)
    if use_trend:
        trend = sma(df["Close"], trend_len)
        trend_ok = df["Close"] >= trend
    else:
        trend_ok = pd.Series(True, index=df.index)

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[(r <= buy_rsi) & trend_ok] = 1
    sig[r >= sell_rsi] = -1
    return sig


def strategy_ma_crossover(df: pd.DataFrame, params: Dict) -> pd.Series:
    """
    Classic trend-following SMA/EMA crossover.
    """
    fast = int(params.get("fast", 20))
    slow = int(params.get("slow", 50))
    ma_type = str(params.get("ma_type", "sma")).lower()  # sma or ema

    if slow <= fast:
        raise ValueError("slow must be > fast")

    ma_fn = sma if ma_type == "sma" else ema
    f = ma_fn(df["Close"], fast)
    s = ma_fn(df["Close"], slow)

    cross_up = (f > s) & (f.shift(1) <= s.shift(1))
    cross_dn = (f < s) & (f.shift(1) >= s.shift(1))

    sig = pd.Series(0, index=df.index, dtype=int)
    sig[cross_up] = 1
    sig[cross_dn] = -1
    return sig


STRATEGIES = {
    "ma_mean_reversion": strategy_mean_reversion_ma,
    "rsi_reversion": strategy_rsi_reversion,
    "ma_crossover": strategy_ma_crossover,
}


# ----------------------------
# Backtest engine (long-only)
# ----------------------------

@dataclass
class BacktestResult:
    ticker: str
    strategy: str
    params: Dict
    summary: Dict[str, float]
    trades: pd.DataFrame
    equity_curve: pd.DataFrame


def backtest_long_only(
    df: pd.DataFrame,
    signal: pd.Series,
    initial_cash: float = 10_000.0,
    risk_per_trade: float = 1.0,  # 1.0 = all-in. Use 0.25 etc for sizing.
    commission_per_trade: float = 0.0,
    slippage_bps: float = 0.0,  # basis points, e.g. 5 = 0.05%
    stop_atr_mult: Optional[float] = 3.0,  # ATR stop, None disables
    take_profit_pct: Optional[float] = None,
    atr_len: int = 14,
    ma_len: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Execution rules:
    - Entries/exits occur at NEXT BAR OPEN after a signal.
    - One position at a time.
    - Size = risk_per_trade * available cash (all-in by default).
    - Optional ATR stop and optional take-profit percent.
    - Slippage: applied to entry/exit prices as bps.
    """
    df = df.copy()
    signal = signal.reindex(df.index).fillna(0).astype(int)

    df["ATR"] = atr(df, atr_len)
    df["VOL_AVG20"] = df["Volume"].rolling(20).mean()

    # Deviation from MA (for transparency, not signals)
    df["MA"] = df["Close"].rolling(ma_len).mean()
    df["DEV"] = df["Close"] / df["MA"] - 1.0

    cash = initial_cash
    shares = 0.0
    entry_price = np.nan
    entry_time = None
    stop_price = np.nan
    tp_price = np.nan
    entry_volume = np.nan
    entry_vol_avg20 = np.nan
    entry_vol_ratio = np.nan
    entry_dev = np.nan

    trades_rows = []
    equity_rows = []

    def slip(px: float, side: str) -> float:
        if slippage_bps <= 0:
            return px
        mult = 1 + (slippage_bps / 10_000.0)
        return px * mult if side == "buy" else px / mult

    idx = df.index.to_list()
    for i in range(len(idx) - 1):
        t = idx[i]
        nxt = idx[i + 1]

        row = df.loc[t]
        next_open = float(df.loc[nxt, "Open"])

        # mark-to-market using close
        equity = cash + shares * float(row["Close"])
        equity_rows.append((
            t,
            cash,
            shares,
            float(row["Close"]),
            float(row["Volume"]) if "Volume" in df.columns else np.nan,
            equity
        ))

        in_pos = shares > 0

        # exits (intraday checks using today's OHLC; execute at next open)
        if in_pos:
            stop_hit = False
            tp_hit = False

            if stop_atr_mult is not None and not np.isnan(stop_price):
                if float(row["Low"]) <= float(stop_price):
                    stop_hit = True

            if take_profit_pct is not None and not np.isnan(tp_price):
                if float(row["High"]) >= float(tp_price):
                    tp_hit = True

            if stop_hit or tp_hit or signal.loc[t] == -1:
                reason = "stop" if stop_hit else ("take_profit" if tp_hit else "signal_exit")
                exit_px = slip(next_open, "sell")
                proceeds = shares * exit_px
                cash = proceeds - commission_per_trade
                pnl = (exit_px - entry_price) * shares - commission_per_trade
                ret = (exit_px / entry_price) - 1.0

                exit_volume = float(df.loc[nxt, "Volume"])
                exit_vol_avg20 = float(df.loc[nxt, "VOL_AVG20"]) if not np.isnan(df.loc[nxt, "VOL_AVG20"]) else np.nan
                exit_vol_ratio = (exit_volume / exit_vol_avg20) if (exit_vol_avg20 and not np.isnan(exit_vol_avg20)) else np.nan
                exit_dev = float(df.loc[nxt, "DEV"]) if not np.isnan(df.loc[nxt, "DEV"]) else np.nan

                trades_rows.append({
                    "entry_time": entry_time,
                    "entry_price": entry_price,
                    "entry_dev": entry_dev,

                    "entry_volume": entry_volume,
                    "entry_vol_avg20": entry_vol_avg20,
                    "entry_vol_ratio": entry_vol_ratio,

                    "exit_time": nxt,
                    "exit_price": exit_px,
                    "exit_dev": exit_dev,

                    "exit_volume": exit_volume,
                    "exit_vol_avg20": exit_vol_avg20,
                    "exit_vol_ratio": exit_vol_ratio,

                    "shares": shares,
                    "pnl": pnl,
                    "ret": ret,
                    "reason": reason,
                })

                shares = 0.0
                entry_price = np.nan
                entry_time = None
                stop_price = np.nan
                tp_price = np.nan
                entry_volume = np.nan
                entry_vol_avg20 = np.nan
                entry_vol_ratio = np.nan
                entry_dev = np.nan
                continue

        # entries
        if not in_pos and signal.loc[t] == 1:
            buy_px = slip(next_open, "buy")
            budget = cash * float(risk_per_trade)
            if budget <= 0:
                continue
            sh = budget / buy_px
            shares = sh
            cash = cash - (sh * buy_px) - commission_per_trade
            entry_price = buy_px
            entry_time = nxt
            entry_dev = float(df.loc[nxt, "DEV"]) if not np.isnan(df.loc[nxt, "DEV"]) else np.nan
            entry_volume = float(df.loc[nxt, "Volume"])
            entry_vol_avg20 = float(df.loc[nxt, "VOL_AVG20"]) if not np.isnan(df.loc[nxt, "VOL_AVG20"]) else np.nan
            entry_vol_ratio = (entry_volume / entry_vol_avg20) if (entry_vol_avg20 and not np.isnan(entry_vol_avg20)) else np.nan

            atr_val = float(row["ATR"]) if not np.isnan(row["ATR"]) else np.nan
            if stop_atr_mult is not None and not np.isnan(atr_val):
                stop_price = entry_price - stop_atr_mult * atr_val
            if take_profit_pct is not None:
                tp_price = entry_price * (1 + float(take_profit_pct))

    # final mark
    last_t = df.index[-1]
    equity = cash + shares * float(df.loc[last_t, "Close"])
    equity_rows.append((
        last_t,
        cash,
        shares,
        float(df.loc[last_t, "Close"]),
        float(df.loc[last_t, "Volume"]) if "Volume" in df.columns else np.nan,
        equity
    ))

    equity_df = pd.DataFrame(equity_rows, columns=["Datetime", "Cash", "Shares", "Close", "Volume", "Equity"]).set_index("Datetime")
    trades_df = pd.DataFrame(trades_rows)

    eq = equity_df["Equity"]
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    dd = (eq / eq.cummax()) - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0

    if not trades_df.empty:
        win_rate = float((trades_df["pnl"] > 0).mean())
        avg_trade = float(trades_df["ret"].mean())
        med_trade = float(trades_df["ret"].median())
        best = float(trades_df["ret"].max())
        worst = float(trades_df["ret"].min())
        n_trades = float(len(trades_df))
    else:
        win_rate = avg_trade = med_trade = best = worst = 0.0
        n_trades = 0.0

    days = (eq.index[-1] - eq.index[0]).days
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (365.0 / days) - 1.0) if days > 0 else 0.0

    summary = {
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "num_trades": n_trades,
        "win_rate": win_rate,
        "avg_trade_return": avg_trade,
        "median_trade_return": med_trade,
        "best_trade_return": best,
        "worst_trade_return": worst,
        "ending_equity": float(eq.iloc[-1]),
    }

    return trades_df, equity_df, summary


def run_one(
    ticker: str,
    df: pd.DataFrame,
    strategy_name: str,
    params: Dict,
    initial_cash: float,
    risk_per_trade: float,
    commission: float,
    slippage_bps: float,
    stop_atr_mult: Optional[float],
    take_profit_pct: Optional[float],
) -> BacktestResult:
    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy_name}'. Choose from: {list(STRATEGIES)}")

    signal = STRATEGIES[strategy_name](df, params)
    trades_df, equity_df, summary = backtest_long_only(
        df=df,
        signal=signal,
        initial_cash=initial_cash,
        risk_per_trade=risk_per_trade,
        commission_per_trade=commission,
        slippage_bps=slippage_bps,
        stop_atr_mult=stop_atr_mult,
        take_profit_pct=take_profit_pct,
        atr_len=int(params.get("atr_len", 14)),
        ma_len=int(params.get("ma_len", 200)),
    )

    return BacktestResult(
        ticker=ticker,
        strategy=strategy_name,
        params=params,
        summary=summary,
        trades=trades_df,
        equity_curve=equity_df,
    )


def parse_kv_list(kv_list: List[str]) -> Dict:
    """
    Parse --param key=value pairs.
    Example: --param ma_len=200 --param buy_dev=-0.1
    """
    out: Dict[str, object] = {}
    for kv in kv_list or []:
        if "=" not in kv:
            raise ValueError(f"Bad param '{kv}'. Use key=value.")
        k, v = kv.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v.lower() in ("true", "false"):
            out[k] = (v.lower() == "true")
        else:
            try:
                if "." in v or "e" in v.lower():
                    out[k] = float(v)
                else:
                    out[k] = int(v)
            except Exception:
                out[k] = v
    return out


def save_outputs(result: BacktestResult, out_dir: str) -> str:
    """
    Save a single Excel workbook with 3 tabs:
      - Summary
      - Trades
      - Equity
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{result.ticker}_{result.strategy}"

    xlsx_path = os.path.join(out_dir, f"{stem}.xlsx")

    summary_df = pd.DataFrame([{
        **{"ticker": result.ticker, "strategy": result.strategy},
        **result.params,
        **result.summary,
    }])

    trades_df = result.trades.copy()
    equity_df = result.equity_curve.copy().reset_index()

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
        trades_df.to_excel(writer, index=False, sheet_name="Trades")
        equity_df.to_excel(writer, index=False, sheet_name="Equity")

    return xlsx_path


def save_html_report(result: BacktestResult, out_dir: str, xlsx_path: str) -> Optional[str]:
    """Create an interactive HTML dashboard (Plotly) from a BacktestResult.

    Includes:
      - Price vs MA with entry/exit markers
      - Volume
      - Equity curve
      - Drawdown

    Returns the HTML file path, or None if Plotly isn't available.
    """
    try:
        import numpy as _np
        import pandas as _pd
        import plotly.graph_objects as _go
        from plotly.subplots import make_subplots as _make_subplots
    except Exception:
        return None

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(xlsx_path))[0]
    html_path = os.path.join(out_dir, f"{stem}.html")

    eq = result.equity_curve.copy()

    # If the frame already has a Datetime column AND Datetime is also the index name,
    # rename the existing column before reset_index() to avoid collisions.
    if "Datetime" in eq.columns:
        eq = eq.rename(columns={"Datetime": "Datetime_col"})

    # Always reset index (this removes any index-level named "Datetime")
    eq = eq.reset_index()

    # After reset_index(), the datetime column might be called "Datetime" (if index name was Datetime)
    # or "index" (if unnamed). Normalize it to "Datetime".
    if "Datetime" not in eq.columns and "index" in eq.columns:
        eq = eq.rename(columns={"index": "Datetime"})

    # Ensure Datetime exists and is datetime typed
    eq["Datetime"] = _pd.to_datetime(eq["Datetime"])
    eq = eq.sort_values("Datetime")


    ma_len = int(result.params.get("ma_len", 200))
    eq["MA"] = eq["Close"].rolling(ma_len, min_periods=1).mean()
    eq["Dev"] = (eq["Close"] / eq["MA"]) - 1.0

    eq["Peak"] = eq["Equity"].cummax()
    eq["Drawdown"] = (eq["Equity"] / eq["Peak"]) - 1.0

    tr = result.trades.copy()
    if not tr.empty:
        tr["entry_time"] = _pd.to_datetime(tr["entry_time"])
        tr["exit_time"] = _pd.to_datetime(tr["exit_time"])

    # Layout: Price (with markers) + Volume + Equity + Drawdown
    fig = _make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.50, 0.15, 0.20, 0.15],
        subplot_titles=("Price vs MA with Trades", "Volume", "Equity", "Drawdown")
    )

    # Price + MA
    fig.add_trace(_go.Scatter(x=eq["Datetime"], y=eq["Close"], name="Close", mode="lines",
                              hovertemplate="Date: %{x|%Y-%m-%d}<br>Close: %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(_go.Scatter(x=eq["Datetime"], y=eq["MA"], name=f"MA {ma_len}", mode="lines",
                              hovertemplate="Date: %{x|%Y-%m-%d}<br>MA: %{y:.2f}<extra></extra>"),
                  row=1, col=1)

    # Entry/exit markers
    if not tr.empty:
        entries = tr[["entry_time", "entry_price", "reason"]].rename(columns={"entry_time": "t", "entry_price": "p"})
        exits = tr[["exit_time", "exit_price", "reason", "ret"]].rename(columns={"exit_time": "t", "exit_price": "p"})

        fig.add_trace(_go.Scatter(
            x=entries["t"], y=entries["p"],
            mode="markers", name="Buy (Entry)",
            marker=dict(symbol="circle", size=7),
            hovertemplate="Entry: %{x|%Y-%m-%d}<br>Price: %{y:.2f}<br>Reason: %{customdata[0]}<extra></extra>",
            customdata=_np.stack([entries["reason"]], axis=-1),
        ), row=1, col=1)

        fig.add_trace(_go.Scatter(
            x=exits["t"], y=exits["p"],
            mode="markers", name="Sell (Exit)",
            marker=dict(symbol="x", size=9),
            hovertemplate="Exit: %{x|%Y-%m-%d}<br>Price: %{y:.2f}<br>Ret: %{customdata[0]:.2%}<br>Reason: %{customdata[1]}<extra></extra>",
            customdata=_np.stack([exits["ret"], exits["reason"]], axis=-1),
        ), row=1, col=1)

    # Volume (bar)
    if "Volume" in eq.columns:
        fig.add_trace(_go.Bar(x=eq["Datetime"], y=eq["Volume"], name="Volume",
                              hovertemplate="Date: %{x|%Y-%m-%d}<br>Vol: %{y:,.0f}<extra></extra>"),
                      row=2, col=1)

    # Equity
    fig.add_trace(_go.Scatter(x=eq["Datetime"], y=eq["Equity"], name="Equity", mode="lines",
                              hovertemplate="Date: %{x|%Y-%m-%d}<br>Equity: %{y:,.0f}<extra></extra>"),
                  row=3, col=1)

    # Drawdown
    fig.add_trace(_go.Scatter(x=eq["Datetime"], y=eq["Drawdown"], name="Drawdown", mode="lines",
                              hovertemplate="Date: %{x|%Y-%m-%d}<br>DD: %{y:.2%}<extra></extra>"),
                  row=4, col=1)

    # Title
    s = {
        "ticker": result.ticker,
        "strategy": result.strategy,
        "cagr": result.summary.get("cagr", _np.nan),
        "max_drawdown": result.summary.get("max_drawdown", _np.nan),
        "num_trades": result.summary.get("num_trades", _np.nan),
        "win_rate": result.summary.get("win_rate", _np.nan),
        "ending_equity": result.summary.get("ending_equity", _np.nan),
    }
    params_bits = []
    for k in ["ma_len", "buy_dev", "sell_dev", "trend_filter", "stop_atrs", "take_profit"]:
        if k in result.params:
            params_bits.append(f"{k}={result.params[k]}")
    params_str = ", ".join(params_bits)

    title = f"{s['ticker']} — {s['strategy']} ({params_str})"
    subtitle = f"CAGR {s['cagr']:.2%} | MaxDD {s['max_drawdown']:.2%} | Trades {int(s['num_trades'])} | Win {s['win_rate']:.1%} | End ${s['ending_equity']:,.0f}"

    fig.update_layout(
        title=dict(text=title + "<br><sup>" + subtitle + "</sup>", x=0.01),
        height=1050,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=55, r=55, t=95, b=45),
    )

    # Price axis on RIGHT
    fig.update_yaxes(side="right", row=1, col=1)

    # Monthly readability + zoom tools
    fig.update_xaxes(
        rangeslider=dict(visible=True),
        rangeselector=dict(buttons=[
            dict(count=6, label="6m", step="month", stepmode="backward"),
            dict(count=1, label="1y", step="year", stepmode="backward"),
            dict(count=2, label="2y", step="year", stepmode="backward"),
            dict(step="all", label="All"),
        ]),
    )
    # Use month-level tick labels (Plotly will thin automatically when zoomed out)
    fig.update_xaxes(tickformat="%Y-%m")

    # Drawdown format
    fig.update_yaxes(tickformat=".0%", row=4, col=1)

    fig.write_html(html_path, include_plotlyjs="cdn")
    return html_path

def _parse_num_list(s: Optional[str], cast=float) -> Optional[List]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def _calmar(summary: Dict[str, float]) -> float:
    # Calmar = CAGR / abs(MaxDrawdown). If dd=0, avoid divide-by-zero.
    dd = abs(float(summary.get("max_drawdown", 0.0)))
    cagr = float(summary.get("cagr", 0.0))
    if dd <= 1e-12:
        return cagr if cagr > 0 else 0.0
    return cagr / dd


def run_grid_search(
    
    ticker: str,
    df: pd.DataFrame,
    strategy_name: str,
    base_params: Dict,
    ma_lens: List[int],
    buy_devs: List[float],
    sell_devs: List[float],
    stop_atrs: List[float],
    take_profits: List[Optional[float]],
    cash: float,
    risk: float,
    commission: float,
    slippage_bps: float,
    out_dir: str,
    top_n: int = 25,
    score: str = "calmar",  # calmar|cagr|total_return
    min_trades: int = 5,
    html_report: bool = True,
) -> str:
    rows = []

    total = len(ma_lens) * len(buy_devs) * len(sell_devs) * len(stop_atrs) * len(take_profits)
    print(f"GRID: running {total} combos...", flush=True)
    i = 0

    for ma_len, buy_dev, sell_dev, stop_atr, tp in itertools.product(
        ma_lens, buy_devs, sell_devs, stop_atrs, take_profits
    ):
        
        i += 1
        if i % 100 == 0:
            print(f"GRID progress: {i}/{total}", flush=True)

        # existing code continues...
        params = dict(base_params)
        params["ma_len"] = int(ma_len)
        params["buy_dev"] = float(buy_dev)
        params["sell_dev"] = float(sell_dev)

        stop_atr_mult = None if (stop_atr is None or float(stop_atr) <= 0) else float(stop_atr)
        take_profit_pct = None if (tp is None or str(tp).lower() == "none") else float(tp)

        result = run_one(
            ticker=ticker,
            df=df,
            strategy_name=strategy_name,
            params=params,
            initial_cash=float(cash),
            risk_per_trade=float(risk),
            commission=float(commission),
            slippage_bps=float(slippage_bps),
            stop_atr_mult=stop_atr_mult,
            take_profit_pct=take_profit_pct,
        )

        # basic filter so “lucky” tiny samples don’t dominate
        n_trades = int(result.summary.get("num_trades", 0) or 0)
        if n_trades < int(min_trades):
            continue

        if score == "cagr":
            score_val = float(result.summary.get("cagr", 0.0))
        elif score == "total_return":
            score_val = float(result.summary.get("total_return", 0.0))
        else:
            score_val = _calmar(result.summary)

        rows.append({
            "ticker": ticker,
            "strategy": strategy_name,
            "score": score_val,
            "ma_len": ma_len,
            "buy_dev": buy_dev,
            "sell_dev": sell_dev,
            "stop_atr": stop_atr_mult,
            "take_profit": take_profit_pct,
            **{k: v for k, v in result.summary.items()},
        })

    if not rows:
        raise ValueError("Grid search produced no results. Try lowering --grid_min_trades or widening ranges.")

    all_df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    top_df = all_df.head(int(top_n)).copy()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{ticker}_{strategy_name}_GRID.xlsx")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        all_df.to_excel(writer, index=False, sheet_name="AllRuns")
        top_df.to_excel(writer, index=False, sheet_name="TopRuns")

    # Optional: also generate a visual report for the single best run
    if html_report and not top_df.empty:
        best = top_df.iloc[0].to_dict()
        best_params = dict(base_params)
        best_params["ma_len"] = int(best["ma_len"])
        best_params["buy_dev"] = float(best["buy_dev"])
        best_params["sell_dev"] = float(best["sell_dev"])

        best_stop = best.get("stop_atr", None)
        best_tp = best.get("take_profit", None)

        best_result = run_one(
            ticker=ticker,
            df=df,
            strategy_name=f"{strategy_name}_BEST",
            params=best_params,
            initial_cash=float(cash),
            risk_per_trade=float(risk),
            commission=float(commission),
            slippage_bps=float(slippage_bps),
            stop_atr_mult=None if best_stop is None else float(best_stop),
            take_profit_pct=None if best_tp is None else float(best_tp),
        )

        best_xlsx = save_outputs(best_result, out_dir)
        best_html = save_html_report(best_result, out_dir, best_xlsx)
        print("\nBest-run files:")
        print(" -", best_xlsx)
        if best_html:
            print(" -", best_html)

    return out_path


def main():
    ap = argparse.ArgumentParser(description="Backtest Strategy Lab (simple long-only)")
    data = ap.add_mutually_exclusive_group(required=True)
    data.add_argument("--ticker", type=str, help="Ticker symbol (uses yfinance)")
    data.add_argument("--csv", type=str, help="Path to CSV with OHLCV")

    ap.add_argument("--start", type=str, default="2013-01-01")
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--strategy", type=str, default="ma_mean_reversion", choices=sorted(STRATEGIES.keys()))
    ap.add_argument("--param", action="append", default=[], help="Strategy parameter key=value (repeatable)")

    ap.add_argument("--cash", type=float, default=10_000.0)
    ap.add_argument("--risk", type=float, default=1.0, help="Fraction of cash per trade (1.0=all-in)")
    ap.add_argument("--commission", type=float, default=0.0)
    ap.add_argument("--slippage_bps", type=float, default=0.0)

    ap.add_argument("--stop_atr", type=float, default=3.0, help="ATR multiple stop (set <=0 to disable)")
    ap.add_argument("--take_profit", type=float, default=None, help="Take profit as decimal (e.g. 0.12 for 12 percent)")

    ap.add_argument("--grid", action="store_true", help="Run grid search for parameter combos (ma_mean_reversion only)")
    ap.add_argument("--top_n", type=int, default=25, help="Top N rows to keep in grid output")
    ap.add_argument("--score", type=str, default="calmar", choices=["calmar", "cagr", "total_return"], help="Ranking metric for grid")
    ap.add_argument("--grid_min_trades", type=int, default=5, help="Filter out results with fewer trades than this")

    ap.add_argument("--grid_ma_lens", type=str, default="50,100,150,200")
    ap.add_argument("--grid_buy_devs", type=str, default="-0.20,-0.18,-0.16,-0.14,-0.12,-0.10,-0.08,-0.06")
    ap.add_argument("--grid_sell_devs", type=str, default="-0.08,-0.06,-0.05,-0.04,-0.03,-0.02,-0.01")
    ap.add_argument("--grid_stop_atrs", type=str, default="3,4,5")
    ap.add_argument("--grid_take_profits", type=str, default="None,0.30,0.40")

    ap.add_argument(
        "--out_dir",
        type=str,
        default=r"C:\Users\dusti\Desktop\Trading Code AI\backtest_outputs"
    )
    ap.add_argument("--html_report", dest="html_report", action="store_true", help="Create interactive HTML report alongside Excel")
    ap.add_argument("--no_html_report", dest="html_report", action="store_false", help="Disable HTML report generation")
    ap.set_defaults(html_report=True)

    args = ap.parse_args()

    params = parse_kv_list(args.param)
    stop_atr_mult = None if (args.stop_atr is None or args.stop_atr <= 0) else float(args.stop_atr)
    take_profit_pct = None if args.take_profit is None else float(args.take_profit)

    if args.csv:
        df = load_data_csv(args.csv)
        ticker = os.path.splitext(os.path.basename(args.csv))[0]
    else:
        ticker = args.ticker.upper().strip()
        df = load_data_yfinance(ticker, start=args.start, end=args.end, auto_adjust=True)

    # ----------------------------
    # GRID MODE
    # ----------------------------
    if args.grid:
        if args.strategy != "ma_mean_reversion":
            raise ValueError("--grid currently supports only --strategy ma_mean_reversion")

        def _parse_int_list(s: str) -> List[int]:
            return [int(x.strip()) for x in s.split(",") if x.strip()]

        def _parse_float_list(s: str) -> List[float]:
            return [float(x.strip()) for x in s.split(",") if x.strip()]

        def _parse_tp_list(s: str) -> List[Optional[float]]:
            out = []
            for x in s.split(","):
                x = x.strip()
                if not x:
                    continue
                if x.lower() == "none":
                    out.append(None)
                else:
                    out.append(float(x))
            return out

        grid_path = run_grid_search(
            ticker=ticker,
            df=df,
            strategy_name=args.strategy,
            base_params=params,  # includes things like trend_filter/trend_len if you pass them via --param
            ma_lens=_parse_int_list(args.grid_ma_lens),
            buy_devs=_parse_float_list(args.grid_buy_devs),
            sell_devs=_parse_float_list(args.grid_sell_devs),
            stop_atrs=_parse_float_list(args.grid_stop_atrs),
            take_profits=_parse_tp_list(args.grid_take_profits),
            cash=float(args.cash),
            risk=float(args.risk),
            commission=float(args.commission),
            slippage_bps=float(args.slippage_bps),
            out_dir=args.out_dir,
            top_n=int(args.top_n),
            score=str(args.score),
            min_trades=int(args.grid_min_trades),
            html_report=bool(args.html_report),
        )

        print("\nSaved grid search:")
        print(" -", grid_path)
        return

    # ----------------------------
    # NORMAL SINGLE RUN (existing code continues)
    # ----------------------------
    result = run_one(
        ticker=ticker,
        df=df,
        strategy_name=args.strategy,
        params=params,
        initial_cash=float(args.cash),
        risk_per_trade=float(args.risk),
        commission=float(args.commission),
        slippage_bps=float(args.slippage_bps),
        stop_atr_mult=stop_atr_mult,
        take_profit_pct=take_profit_pct,
    )

    print("\n=== Summary ===")
    for k, v in result.summary.items():
        if any(x in k for x in ("rate", "return", "drawdown", "cagr")):
            print(f"{k:>18}: {v:>10.2%}")
        else:
            print(f"{k:>18}: {v:>10.2f}")

    xlsx_path = save_outputs(result, args.out_dir)
    html_path = None
    if getattr(args, 'html_report', False):
        html_path = save_html_report(result, args.out_dir, xlsx_path)
    print("\nSaved:")
    print(" -", xlsx_path)
    if html_path:
        print(" -", html_path)

    print("\nQuick examples:")
    print("  Mean reversion: --strategy ma_mean_reversion --param ma_len=200 --param buy_dev=-0.12 --param sell_dev=-0.02 --stop_atr 3")
    print("  RSI reversion:  --strategy rsi_reversion --param rsi_len=14 --param buy_rsi=25 --param sell_rsi=50 --stop_atr 3")
    print("  MA crossover:   --strategy ma_crossover --param fast=20 --param slow=50 --param ma_type=ema --stop_atr 3")


if __name__ == "__main__":
    main()
