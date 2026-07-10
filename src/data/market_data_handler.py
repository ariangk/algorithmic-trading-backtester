"""Chronological conversion of market data frames into candle events."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from src.events.events import MarketDataEvent


class MarketDataHandler:
    """Converts historical candles into chronological MarketDataEvents."""

    def __init__(self, data: dict[str, pd.DataFrame], timeframe: str) -> None:
        self.data = data
        self.timeframe = timeframe


    def stream_batches(self) -> Iterator[tuple[pd.Timestamp, list[MarketDataEvent]]]:
        """Yield all asset events for the same timestamp together.

        Batch processing lets the backtester rank same-day signals before
        position slots are consumed, avoiding alphabetical first-come-first-serve
        bias.
        """
        all_timestamps = sorted({timestamp for df in self.data.values() for timestamp in df.index})

        for timestamp in all_timestamps:
            events: list[MarketDataEvent] = []

            for symbol in sorted(self.data.keys()):
                df = self.data[symbol]

                if timestamp not in df.index:
                    continue

                row = df.loc[timestamp]
                events.append(MarketDataEvent(timestamp=timestamp.to_pydatetime(), symbol=symbol, open=row["open"], high=row["high"], 
                                              low=row["low"], close=row["close"], volume=row["volume"], timeframe=self.timeframe))
                
            if events:
                yield timestamp, events
