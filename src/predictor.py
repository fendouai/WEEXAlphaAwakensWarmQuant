from __future__ import annotations

import numpy as np
import pandas as pd


class NaivePredictor:
    """Uses the latest close price to construct a ±1% narrow band for dependency-free demo."""

    def predict(self, hist_df: pd.DataFrame, pred_len: int) -> pd.DataFrame:
        last_close = float(hist_df["Close"].iloc[-1])
        close = np.full(pred_len, last_close)
        high = close * 1.01
        low = close * 0.99
        return pd.DataFrame({"high": high, "low": low, "close": close})


class StatsPredictor:
    """
    Statistical predictor: extrapolates future range using historical volatility.
    Predicts high/low = latest close ± k * std(close[-lookback:]).
    """

    def __init__(self, k: float = 1.2):
        self.k = k

    def predict(self, hist_df: pd.DataFrame, pred_len: int) -> pd.DataFrame:
        closes = hist_df["Close"].astype(float)
        last_close = float(closes.iloc[-1])
        std = float(closes.std(ddof=0))
        band = self.k * std
        high = np.full(pred_len, last_close + band)
        low = np.full(pred_len, last_close - band)
        close = np.full(pred_len, last_close)
        return pd.DataFrame({"high": high, "low": low, "close": close})


class KronosPredictorWrapper:
    """Wrapper for Kronos inference, requires kronos conda environment."""

    def __init__(self, model_name: str, tokenizer_name: str, device: str, sample_count: int = 1):
        import sys
        from pathlib import Path

        kronos_root = Path(__file__).resolve().parent.parent / "Kronos"
        sys.path.append(str(kronos_root))
        from model import Kronos, KronosTokenizer, KronosPredictor

        self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
        self.model = Kronos.from_pretrained(model_name)
        self.predictor = KronosPredictor(self.model, self.tokenizer, device=device, max_context=512)
        self.sample_count = sample_count

    def predict(self, hist_df: pd.DataFrame, pred_len: int) -> pd.DataFrame:
        df = hist_df.copy()
        df["timestamps"] = pd.to_datetime(df["Date"])

        x_df = df[["Open", "High", "Low", "Close"]].rename(
            columns={"Open": "open", "High": "high", "Low": "low", "Close": "close"}
        )
        if "Volume BTC" in df.columns:
            x_df["volume"] = df["Volume BTC"].astype(float)
        else:
            x_df["volume"] = 0.0

        x_timestamp = pd.Series(pd.to_datetime(df["timestamps"]).values)
        last_ts = x_timestamp.iloc[-1]
        y_timestamp = pd.Series(pd.date_range(start=last_ts, periods=pred_len + 1, freq="D")[1:])

        pred_df = self.predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=1.0,
            top_p=0.9,
            sample_count=self.sample_count,
        )
        return pred_df[["high", "low", "close"]]


def create_predictor(
    name: str,
    k_stat: float = 1.2,
    device: str = "cpu",
    model: str = None,
    tokenizer: str = None,
    sample_count: int = 1,
):
    name = name.lower()
    if name == "naive":
        return NaivePredictor()
    if name == "stat":
        return StatsPredictor(k=k_stat)
    if name == "kronos":
        return KronosPredictorWrapper(
            model_name=model or "NeoQuasar/Kronos-small",
            tokenizer_name=tokenizer or "NeoQuasar/Kronos-Tokenizer-base",
            device=device,
            sample_count=sample_count,
        )
    raise ValueError(f"unknown predictor: {name}")
