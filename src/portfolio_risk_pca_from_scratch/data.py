"""CSV loading and return calculations."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PriceTable:
    dates: list[str]
    symbols: list[str]
    prices: list[list[float]]


def load_price_csv(path: str | Path) -> PriceTable:
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        if len(header) < 3 or header[0].lower() != "date":
            raise ValueError("Expected CSV with columns: date,<symbol>,<symbol>...")
        symbols = header[1:]
        dates: list[str] = []
        prices: list[list[float]] = []
        for raw in reader:
            if not raw:
                continue
            dates.append(raw[0])
            prices.append([float(value) for value in raw[1:]])
    return PriceTable(dates=dates, symbols=symbols, prices=prices)


def log_returns(prices: list[list[float]]) -> list[list[float]]:
    if len(prices) < 2:
        raise ValueError("Need at least two price rows")
    returns: list[list[float]] = []
    for current, previous in zip(prices[1:], prices[:-1]):
        returns.append([math.log(curr / prev) for curr, prev in zip(current, previous)])
    return returns
