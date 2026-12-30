"""Stock data -> features (known at the close of day t) and target (day t+1)."""
import numpy as np
import pandas as pd

FEATURES = ["vol_1", "vol_5", "vol_22", "vol_66", "ret", "ret_neg", "ret_5", "volume_rel"]
HAR = [0, 1, 2]  # columns used by the linear benchmark


def load_prices(source="arch"):
    """'arch' = S&P 500 1999-2018 bundled with the arch package; 'yahoo:SPY' = download;
    anything else = path to a CSV with Date,Open,High,Low,Close,Volume."""
    if source == "arch":
        import arch.data.sp500
        df = arch.data.sp500.load()
    elif source.startswith("yahoo:"):
        import yfinance as yf
        df = yf.download(source[6:], start="1999-01-01", auto_adjust=False, progress=False)
        if df.empty:
            raise RuntimeError("Yahoo returned no data; use a CSV instead")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    else:
        df = pd.read_csv(source, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()[["High", "Low", "Close", "Volume"]].dropna()
    return df[df.High > df.Low]


def make_dataset(df):
    """Target = log Parkinson variance of the NEXT day. Parkinson uses only high and low:
    the 'open' of this index is a copy of the previous close until about 2007."""
    y = np.log(np.log(df.High / df.Low) ** 2 / (4 * np.log(2)))
    r = 100 * np.log(df.Close).diff()
    lv = np.log(df.Volume.clip(lower=1))
    X = pd.DataFrame({
        "vol_1": y, "vol_5": y.rolling(5).mean(), "vol_22": y.rolling(22).mean(),
        "vol_66": y.rolling(66).mean(), "ret": r, "ret_neg": r.clip(upper=0),
        "ret_5": r.rolling(5).sum(), "volume_rel": lv - lv.rolling(22).mean()})[FEATURES]
    target = y.shift(-1)
    target_date = pd.Series(df.index, index=df.index).shift(-1)
    ok = X.notna().all(axis=1) & target.notna()
    return X[ok].to_numpy(), target[ok].to_numpy(), pd.DatetimeIndex(target_date[ok])
