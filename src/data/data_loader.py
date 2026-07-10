"""Historical OHLCV download and normalization through Yahoo Finance."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger(__name__)

class DataLoader:
    """Load and normalize historical OHLCV data from yfinance."""

    YFINANCE_INTERVAL_BY_TIMEFRAME = {"1d": "1d", "1h": "1h"}

    def load_history(self, symbols: Iterable[str], start_date: str, end_date: str, timeframe: str) -> dict[str, pd.DataFrame]:
        """Download and normalize candles for every requested symbol."""
        if timeframe not in self.YFINANCE_INTERVAL_BY_TIMEFRAME:
            raise ValueError(f"Unsupported timeframe for yfinance: {timeframe}")

        interval = self.YFINANCE_INTERVAL_BY_TIMEFRAME[timeframe]
        data: dict[str, pd.DataFrame] = {}

        for symbol in symbols:
            logger.info("Loading data for %s", symbol)

            try:
                import yfinance as yf
            except ImportError as exc:
                raise ImportError("yfinance is required for downloading market data. Install dependencies with: pip install -r requirements.txt") from exc

            download_end_date = self._download_end_date(end_date, timeframe)
            df = yf.download(symbol, start=start_date, end=download_end_date, interval=interval, auto_adjust=True, progress=False, threads=False)
            normalized = self._normalize_ohlcv(df, symbol)

            if normalized.empty:
                logger.warning("No usable data returned for %s", symbol)
                continue

            data[symbol] = normalized

        if not data:
            raise ValueError("No market data could be loaded for the configured assets.")

        return data

    @staticmethod
    def _download_end_date(end_date: str, timeframe: str) -> str:
        if timeframe == "1d":
            try:
                return (datetime.fromisoformat(str(end_date)) + timedelta(days=1)).date().isoformat()
            except ValueError:
                return end_date
            
        return end_date

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        normalized = df.copy()

        if isinstance(normalized.columns, pd.MultiIndex):
            normalized.columns = [col[0] for col in normalized.columns]

        rename_map = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume"}
        normalized = normalized.rename(columns=rename_map)
        required = ["open", "high", "low", "close", "volume"]
        missing = [col for col in required if col not in normalized.columns]
        
        if missing:
            raise ValueError(f"Missing OHLCV columns for {symbol}: {missing}")

        normalized = normalized[required].dropna()
        normalized = normalized[normalized["close"] > 0]
        normalized.index = pd.to_datetime(normalized.index).tz_localize(None)
        normalized = normalized.sort_index()
        return normalized
