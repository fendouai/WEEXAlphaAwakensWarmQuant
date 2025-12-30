from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class GridConfig:
    """Static configuration for a grid strategy."""

    grid_num: int
    low: float
    high: float
    fund_init: float

    @property
    def middle_price(self) -> float:
        return (self.low + self.high) / 2

    @property
    def grid_size(self) -> float:
        return (self.high - self.low) / self.grid_num

    @property
    def invest_per_grid(self) -> float:
        return self.fund_init / (self.grid_num / 2)


class Position:
    """Minimal position tracker used by the grid trader."""

    def __init__(self, fund: float):
        self.fund = fund
        self.stock = 0.0
        self.price = 0.0
        self.value = 0.0

    def buy(self, price: float, quantity: float) -> None:
        self.price = price
        self.fund = self.fund - price * quantity
        self.stock = self.stock + quantity
        self.value = self.stock * self.price + self.fund
        print("buy", price, quantity)
        self.view_position()

    def sell(self, price: float, quantity: float) -> None:
        self.price = price
        self.fund = self.fund + price * quantity
        self.stock = self.stock - quantity
        self.value = self.stock * self.price + self.fund
        print("sell", price, quantity)
        self.view_position()

    def view_position(self) -> None:
        print("fund:", self.fund)
        print("stock:", self.stock)
        print("value", self.value)


class GridStrategy:
    """
    Same grid logic as the original Grid/GridStrategyBackTesting implementation.
    It tracks how many buy levels have been crossed and buys/sells when price
    leaves a grid bucket. This class stays simple to serve as the baseline grid.
    """

    def __init__(self, config: GridConfig, position: Optional[Position] = None):
        self.config = config
        self.position = position or Position(config.fund_init)
        self.buy_num = 0

    def _should_buy(self, price: float) -> bool:
        if price >= (self.config.middle_price - self.config.grid_size):
            return False
        low_grid_num = (self.config.middle_price - price) // self.config.grid_size
        return low_grid_num > self.buy_num

    def _should_sell(self, price: float) -> bool:
        if price <= (self.config.middle_price + self.config.grid_size):
            return False
        if self.buy_num <= 0:
            return False
        high_grid_num = (self.config.high - price) // self.config.grid_size + 2
        return high_grid_num < self.buy_num

    def step(self, price: float) -> str:
        """
        Process a single price tick. Returns one of: 'BUY', 'SELL', 'HOLD'.
        """
        if self._should_buy(price):
            qty = self.config.invest_per_grid / price
            self.position.buy(price, qty)
            self.buy_num += 1
            return "BUY"
        if self._should_sell(price):
            qty = self.position.stock / self.buy_num
            self.position.sell(price, qty)
            self.buy_num -= 1
            return "SELL"
        return "HOLD"


class GridBacktester:
    """Generic backtester that replays a price series with the grid logic."""

    def __init__(
        self,
        prices: Sequence[float],
        config: GridConfig,
        reverse_chronological: bool = True,
    ):
        self.prices = list(prices)
        self.config = config
        self.reverse_chronological = reverse_chronological
        self.strategy = GridStrategy(config)
        self.portfolio_values: List[float] = []

    def run(self) -> Tuple[float, float, float]:
        price_iter: Iterable[float] = (
            reversed(self.prices) if self.reverse_chronological else self.prices
        )
        for price in price_iter:
            self.strategy.step(price)
            # mark-to-market to keep portfolio value in sync even when no trade happens
            self.strategy.position.price = price
            self.strategy.position.value = self.strategy.position.stock * price + self.strategy.position.fund
            self.portfolio_values.append(self.strategy.position.value)

        return self.calculate_metrics(len(self.prices))

    def calculate_metrics(self, trading_days: int) -> Tuple[float, float, float]:
        returns = np.array(self.portfolio_values, dtype=float)
        daily_returns = np.diff(returns) / returns[:-1]

        total_return = returns[-1] / returns[0] - 1
        cagr = (1 + total_return) ** (365 / trading_days) - 1

        running_max = np.maximum.accumulate(returns)
        drawdowns = (running_max - returns) / running_max
        max_drawdown = float(np.max(drawdowns))

        sharpe_ratio = float(np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252))
        return cagr, max_drawdown, sharpe_ratio


class TradingStrategy:
    """
    High-level wrapper kept for compatibility with the existing main.py entrypoint.
    It builds a GridStrategy under the hood and exposes an analyze_market API.
    """

    def __init__(
        self,
        grid_num: int = 20,
        fund_init: float = 10000,
        price_bounds: Optional[Tuple[float, float]] = None,
    ):
        self.grid_num = grid_num
        self.fund_init = fund_init
        self.price_bounds = price_bounds
        self.strategy: Optional[GridStrategy] = None

        if price_bounds:
            self.strategy = self._build_strategy(price_bounds)

    def _build_strategy(self, bounds: Tuple[float, float]) -> GridStrategy:
        low, high = bounds
        config = GridConfig(
            grid_num=self.grid_num,
            low=low,
            high=high,
            fund_init=self.fund_init,
        )
        return GridStrategy(config)

    def analyze_market(self, market_data: Dict[str, float]) -> Dict[str, float]:
        """
        Generate a grid-based signal for the given market price.
        Expects market_data to contain at least a 'price' key.
        """
        price = float(market_data["price"])

        if self.strategy is None:
            # Build a symmetric grid around the current price if no bounds were supplied.
            bound_span = price * 0.1
            self.strategy = self._build_strategy((price - bound_span, price + bound_span))

        signal = self.strategy.step(price)
        confidence = 1.0 if signal in ("BUY", "SELL") else 0.0

        return {
            "signal": signal,
            "confidence": confidence,
            "grid_levels_hit": self.strategy.buy_num,
        }


@dataclass
class AIGridParams:
    buffer: float = 0.03
    recalc_threshold: float = 0.01
    downside_gap: float = 0.03
    panic_clear_pct: float = 0.07
    update_every: int = 4
    pred_len: int = 24
    lookback: int = 400
    allow_margin: bool = False


class AIGrid:
    """
    AI-assisted grid wrapper: uses GridStrategy as the underlying engine,
    dynamically adjusts ranges and controls buy/sell switches.
    """

    def __init__(self, config: GridConfig, params: AIGridParams, predictor=None, logger=None):
        self.strategy = GridStrategy(config)
        self.params = params
        self.predictor = predictor
        self.logger = logger
        self.pause_buy = False
        self.panic_clear = False
        self.last_pred_low: Optional[float] = None
        self.last_pred_high: Optional[float] = None

    def apply_prediction(self, pred_df, spot: float, skip_update: bool = False):
        pred_low = float(pred_df["low"].min())
        pred_high = float(pred_df["high"].max())
        pred_mid = float(pred_df["close"].mean())

        buffered_high = pred_high * (1 + self.params.buffer)
        buffered_low = pred_low * (1 - self.params.buffer)
        span = buffered_high - buffered_low
        target_low = pred_mid - span / 2
        target_high = pred_mid + span / 2
        prev_low = self.strategy.config.low
        prev_high = self.strategy.config.high
        updated = False

        if not skip_update:
            low_change = abs(target_low - self.strategy.config.low) / max(1e-9, abs(self.strategy.config.low))
            high_change = abs(target_high - self.strategy.config.high) / max(1e-9, abs(self.strategy.config.high))
            if max(low_change, high_change) >= self.params.recalc_threshold:
                self.strategy.config.low = target_low
                self.strategy.config.high = target_high
                updated = True

        self.last_pred_low = pred_low
        self.last_pred_high = pred_high
        self.pause_buy = pred_low < spot * (1 - self.params.downside_gap)
        self.panic_clear = pred_low < spot * (1 - self.params.panic_clear_pct)

        if self.logger:
            self.logger.info(
                "[AI Prediction] spot=%.2f pred_low=%.2f pred_high=%.2f pred_mid=%.2f "
                "-> target_low=%.2f target_high=%.2f pause_buy=%s panic_clear=%s skip_update=%s",
                spot,
                pred_low,
                pred_high,
                pred_mid,
                target_low,
                target_high,
                self.pause_buy,
                self.panic_clear,
                skip_update,
            )
        else:
            print(
                f"[AI Prediction] spot={spot:.2f} pred_low={pred_low:.2f} pred_high={pred_high:.2f} "
                f"pred_mid={pred_mid:.2f} -> target_low={target_low:.2f} target_high={target_high:.2f} "
                f"pause_buy={self.pause_buy} panic_clear={self.panic_clear} skip_update={skip_update}"
            )
        return {
            "pred_low": pred_low,
            "pred_high": pred_high,
            "pred_mid": pred_mid,
            "target_low": target_low,
            "target_high": target_high,
            "pause_buy": self.pause_buy,
            "panic_clear": self.panic_clear,
            "updated": updated,
            "prev_low": prev_low,
            "prev_high": prev_high,
            "new_low": self.strategy.config.low,
            "new_high": self.strategy.config.high,
        }

    def step(self, price: float) -> str:
        if self.panic_clear and self.strategy.position.stock > 0:
            self.strategy.position.sell(price, self.strategy.position.stock)
            self.strategy.buy_num = 0
            return "SELL_ALL"

        # buy path
        if (
            not self.pause_buy
            and self.strategy._should_buy(price)
            and (self.params.allow_margin or self.strategy.position.fund >= self.strategy.config.invest_per_grid - 1e-9)
        ):
            qty = self.strategy.config.invest_per_grid / price
            self.strategy.position.buy(price, qty)
            self.strategy.buy_num += 1
            return "BUY"

        # sell path
        if self.strategy._should_sell(price):
            qty = self.strategy.position.stock / self.strategy.buy_num
            self.strategy.position.sell(price, qty)
            self.strategy.buy_num -= 1
            return "SELL"

        # mark-to-market
        self.strategy.position.price = price
        self.strategy.position.value = self.strategy.position.stock * price + self.strategy.position.fund
        return "HOLD"
