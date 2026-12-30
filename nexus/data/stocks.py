"""S&P 500 prices -> features known at the close of day t, and the target for day t+1."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["vol_1", "vol_5", "vol_22", "ret", "ret_neg"]
HAR = (0, 1, 2)                       # columns used by the linear benchmark
COLUMNS = ["High", "Low", "Close", "Volume"]
CACHE = Path(__file__).resolve().parents[2] / "data_cache"


def load_prices(source="yahoo", symbol="^GSPC", start="1999-01-01"):
    """yahoo: the newest cached download, or a new one if there is none.
    arch:  the S&P 500 data shipped with the arch package (1999-2018).
    other: path of a CSV file with columns Date, High, Low, Close, Volume.
    Returns (prices, description of where they came from)."""
    if source == "yahoo":
        name = symbol.strip("^")
        files = sorted(CACHE.glob(f"{name}_*.csv"))
        if not files:
            CACHE.mkdir(exist_ok=True)
            files = [CACHE / f"{name}_{date.today()}.csv"]
            _download(symbol, start).to_csv(files[0])
        df, origin = pd.read_csv(files[-1], parse_dates=["Date"], index_col="Date"), files[-1].name
    elif source == "arch":
        import arch.data.sp500
        df, origin = arch.data.sp500.load(), "arch package, 1999-2018"
    else:
        df, origin = pd.read_csv(source, parse_dates=["Date"], index_col="Date"), Path(source).name
    return df.sort_index()[COLUMNS], origin


def _download(symbol, start):
    import yfinance as yf
    df = yf.download(symbol, start=start, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError("Yahoo returned no data. Use source: arch, or a CSV file.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    return df.loc[df.index < pd.Timestamp(date.today()), COLUMNS]     # today's row may be unfinished


def clean(df):
    """Drop unusable rows. Returns the clean prices and a report of what was found."""
    missing = df[["High", "Low", "Close"]].isna().any(axis=1)
    impossible = ~missing & ((df.Low <= 0) | (df.High < df.Low))
    flat = ~missing & ~impossible & (df.High == df.Low)
    repeated = pd.Series(df.index.duplicated(), index=df.index)
    drop = missing | impossible | flat | repeated
    good = df[~drop]
    outside = (good.Close > good.High * 1.0001) | (good.Close < good.Low * 0.9999)
    gaps = good.index.to_series().diff().dt.days
    report = dict(rows=len(df), first=str(df.index[0].date()), last=str(df.index[-1].date()),
                  missing=int(missing.sum()), impossible=int(impossible.sum()), repeated=int(repeated.sum()),
                  high_equals_low=[str(d.date()) for d in df.index[flat]],
                  close_outside_range=int(outside.sum()), longest_gap_days=int(gaps.max()),
                  longest_gap_ends=str(gaps.idxmax().date()), used=len(good))
    return good, report


def make_dataset(df):
    """y = log Parkinson variance, ln( ln(H/L)^2 / (4 ln 2) ). The row of day t holds features
    known at its close; its target is y of the next trading day, and `dates` is that next day."""
    y = np.log(np.log(df.High / df.Low) ** 2 / (4 * np.log(2)))
    r = 100 * np.log(df.Close).diff()
    X = pd.DataFrame({"vol_1": y, "vol_5": y.rolling(5).mean(), "vol_22": y.rolling(22).mean(),
                      "ret": r, "ret_neg": r.clip(upper=0)})[FEATURES]
    target = y.shift(-1)
    dates = pd.Series(df.index, index=df.index).shift(-1)
    ok = X.notna().all(axis=1) & target.notna()
    return X[ok].to_numpy(), target[ok].to_numpy(), pd.DatetimeIndex(dates[ok])


def load_dataset(source="yahoo", symbol="^GSPC", first="2000-01-01", last=None):
    """Features, targets, target dates and the data report. `last` cuts the prices themselves."""
    prices, origin = load_prices(source, symbol)
    if last is not None:
        prices = prices[:last]
    prices, report = clean(prices)
    X, y, dates = make_dataset(prices)
    keep = dates >= first
    return X[keep], y[keep], dates[keep], {"source": origin, **report}
