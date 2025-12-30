from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ai_logger import AILogger
from config import load_settings
from predictor import create_predictor
from strategy import AIGrid, AIGridParams, GridConfig
from weex_client import WeexClient


def load_prices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=1, skip_blank_lines=True)
    df = df.dropna()
    # Reverse to chronological order
    df = df.iloc[::-1].reset_index(drop=True)
    return df


def compute_init_bounds(df: pd.DataFrame, lookback: int, init_mode: str, init_band_pct: float) -> tuple[float, float]:
    window = df.iloc[-lookback:]
    if init_mode == "data_range":
        return float(window["Low"].min()), float(window["High"].max())
    spot = float(window["Close"].iloc[-1])
    band = spot * init_band_pct
    return spot - band, spot + band


def _ts_to_datetime(ts_value: float) -> datetime:
    if ts_value > 1e12:
        ts_value = ts_value / 1000.0
    return datetime.fromtimestamp(ts_value)


def parse_weex_klines(payload: Dict) -> pd.DataFrame:
    data = payload
    if isinstance(payload, dict):
        data = payload.get("data", payload)
        if isinstance(data, dict) and "data" in data:
            data = data.get("data")

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("WEEX kline response is empty or not a list")

    rows = []
    for item in data:
        if isinstance(item, dict):
            ts_value = item.get("timestamp") or item.get("ts") or item.get("time")
            rows.append(
                {
                    "Date": _ts_to_datetime(float(ts_value)) if ts_value else datetime.utcnow(),
                    "Open": float(item.get("open", item.get("o"))),
                    "High": float(item.get("high", item.get("h"))),
                    "Low": float(item.get("low", item.get("l"))),
                    "Close": float(item.get("close", item.get("c"))),
                    "Volume BTC": float(item.get("volume", item.get("v", 0.0))),
                }
            )
        else:
            # Assume [timestamp, open, high, low, close, volume, ...]
            ts_value = float(item[0]) if len(item) > 0 else time.time()
            rows.append(
                {
                    "Date": _ts_to_datetime(ts_value),
                    "Open": float(item[1]),
                    "High": float(item[2]),
                    "Low": float(item[3]),
                    "Close": float(item[4]),
                    "Volume BTC": float(item[5]) if len(item) > 5 else 0.0,
                }
            )

    return pd.DataFrame(rows)


def build_ai_logger(args, settings) -> AILogger:
    return AILogger(
        model_version=args.ai_model_version or settings.ai_model_version,
        ai_log_url=args.ai_log_url or settings.ai_log_url,
        api_key=settings.ai_log_api_key,
        timeout=settings.ai_log_timeout,
    )


def log_prediction(ai_logger: AILogger, symbol: str, ts: datetime, spot: float, lookback: int, pred_len: int, hist_df: pd.DataFrame, pred_meta: Dict) -> None:
    hist_stats = {
        "close_last": float(hist_df["Close"].iloc[-1]),
        "close_std": float(hist_df["Close"].std(ddof=0)),
        "low_min": float(hist_df["Low"].min()),
        "high_max": float(hist_df["High"].max()),
    }
    ai_logger.log_decision(
        input_data={
            "symbol": symbol,
            "timestamp": str(ts),
            "spot": spot,
            "lookback": lookback,
            "pred_len": pred_len,
            "hist_stats": hist_stats,
        },
        output_signal={
            "action": "UPDATE_GRID" if pred_meta["updated"] else "KEEP_GRID",
            "pred_low": pred_meta["pred_low"],
            "pred_high": pred_meta["pred_high"],
            "pred_mid": pred_meta["pred_mid"],
            "target_low": pred_meta["target_low"],
            "target_high": pred_meta["target_high"],
            "pause_buy": pred_meta["pause_buy"],
            "panic_clear": pred_meta["panic_clear"],
        },
        order_details={
            "order_id": None,
            "mode": "live",
            "grid_low_prev": pred_meta["prev_low"],
            "grid_high_prev": pred_meta["prev_high"],
            "grid_low_new": pred_meta["new_low"],
            "grid_high_new": pred_meta["new_high"],
        },
        meta={"event": "prediction_update"},
    )


def log_trade(
    ai_logger: AILogger,
    symbol: str,
    ts: datetime,
    price: float,
    signal: str,
    qty_delta: float,
    order_id: str,
    fund_before: float,
    stock_before: float,
    fund_after: float,
    stock_after: float,
    pause_buy: bool,
    panic_clear: bool,
    grid_low: float,
    grid_high: float,
    mode: str,
    status: str,
) -> None:
    side = "BUY" if signal == "BUY" else "SELL"
    ai_logger.log_decision(
        input_data={
            "symbol": symbol,
            "timestamp": str(ts),
            "spot": price,
            "grid_low": grid_low,
            "grid_high": grid_high,
            "pause_buy": pause_buy,
            "panic_clear": panic_clear,
            "fund_before": fund_before,
            "stock_before": stock_before,
        },
        output_signal={
            "signal": signal,
            "confidence": 1.0,
        },
        order_details={
            "order_id": order_id,
            "mode": mode,
            "symbol": symbol,
            "side": side,
            "price": price,
            "quantity": abs(qty_delta),
            "fund_after": fund_after,
            "stock_after": stock_after,
        },
    )
    ai_logger.log_execution(
        order_details={
            "order_id": order_id,
            "mode": mode,
            "symbol": symbol,
            "side": side,
            "price": price,
            "quantity": abs(qty_delta),
            "status": status,
            "timestamp": str(ts),
        }
    )


def run_paper(args) -> None:
    settings = load_settings()
    ai_logger = build_ai_logger(args, settings)

    prices_df = load_prices(args.data)
    prices_df["Date"] = pd.to_datetime(prices_df["Date"])
    if len(prices_df) < args.lookback + args.pred_len + 1:
        raise ValueError("Data length insufficient to cover lookback and pred_len")

    predictor = create_predictor(
        name=args.predictor,
        k_stat=args.k_stat,
        device=args.device,
        model=args.kronos_model,
        tokenizer=args.kronos_tokenizer,
        sample_count=args.predict_samples,
    )

    init_low, init_high = compute_init_bounds(prices_df, args.lookback, args.init_mode, args.init_band_pct)
    ai_grid = AIGrid(
        GridConfig(grid_num=args.grid_num, low=init_low, high=init_high, fund_init=args.fund_init),
        AIGridParams(
            buffer=args.buffer,
            recalc_threshold=args.recalc_threshold,
            downside_gap=args.downside_gap,
            panic_clear_pct=args.panic_clear_pct,
            update_every=args.update_every,
            pred_len=args.pred_len,
            lookback=args.lookback,
        ),
        logger=logging.getLogger(__name__),
        predictor=predictor,
    )

    last_pred = None
    order_seq = 0

    for i in range(args.lookback, len(prices_df)):
        price = float(prices_df["Close"].iloc[i])
        ts = prices_df["Date"].iloc[i]
        step_offset = i - args.lookback

        if (step_offset % ai_grid.params.update_every == 0) or last_pred is None:
            hist_slice = prices_df.iloc[i - args.lookback : i + 1]
            last_pred = predictor.predict(hist_slice, ai_grid.params.pred_len)
            pred_meta = ai_grid.apply_prediction(
                last_pred,
                price,
                skip_update=args.retain_initial_grid and ai_grid.last_pred_low is None,
            )
            log_prediction(
                ai_logger,
                args.symbol,
                ts,
                price,
                args.lookback,
                args.pred_len,
                hist_slice,
                pred_meta,
            )

        fund_before = ai_grid.strategy.position.fund
        stock_before = ai_grid.strategy.position.stock
        grid_low = ai_grid.strategy.config.low
        grid_high = ai_grid.strategy.config.high

        signal = ai_grid.step(price)
        if signal in ("BUY", "SELL", "SELL_ALL"):
            order_seq += 1
            qty_delta = ai_grid.strategy.position.stock - stock_before
            log_trade(
                ai_logger,
                args.symbol,
                ts,
                price,
                signal,
                qty_delta,
                f"SIM-{order_seq}",
                fund_before,
                stock_before,
                ai_grid.strategy.position.fund,
                ai_grid.strategy.position.stock,
                ai_grid.pause_buy,
                ai_grid.panic_clear,
                grid_low,
                grid_high,
                mode="paper",
                status="filled",
            )

    logging.info("Paper run finished. Total orders: %s", order_seq)


def run_weex(args) -> None:
    settings = load_settings()
    ai_logger = build_ai_logger(args, settings)

    if not settings.weex_api_key or not settings.weex_secret_key or not settings.weex_passphrase:
        raise ValueError("WEEX API credentials are missing (WEEX_API_KEY/WEEX_SECRET_KEY/WEEX_PASSPHRASE)")

    client = WeexClient(
        api_key=settings.weex_api_key,
        secret_key=settings.weex_secret_key,
        passphrase=settings.weex_passphrase,
        base_url=settings.weex_base_url,
        ticker_endpoint=settings.weex_ticker_endpoint,
        kline_endpoint=settings.weex_kline_endpoint,
        order_endpoint=settings.weex_order_endpoint,
    )

    predictor = create_predictor(
        name=args.predictor,
        k_stat=args.k_stat,
        device=args.device,
        model=args.kronos_model,
        tokenizer=args.kronos_tokenizer,
        sample_count=args.predict_samples,
    )

    last_pred = None
    ai_grid: Optional[AIGrid] = None
    step_offset = 0
    order_seq = 0

    while True:
        klines = client.get_klines(args.symbol, args.interval, args.lookback + 1)
        df = parse_weex_klines(klines)
        df = df.sort_values("Date").reset_index(drop=True)
        if len(df) < args.lookback + 1:
            logging.warning("Insufficient kline length, waiting for more data")
            time.sleep(args.poll_seconds)
            continue

        spot = float(df["Close"].iloc[-1])
        ts = df["Date"].iloc[-1]

        if ai_grid is None:
            init_low, init_high = compute_init_bounds(df, args.lookback, args.init_mode, args.init_band_pct)
            ai_grid = AIGrid(
                GridConfig(grid_num=args.grid_num, low=init_low, high=init_high, fund_init=args.fund_init),
                AIGridParams(
                    buffer=args.buffer,
                    recalc_threshold=args.recalc_threshold,
                    downside_gap=args.downside_gap,
                    panic_clear_pct=args.panic_clear_pct,
                    update_every=args.update_every,
                    pred_len=args.pred_len,
                    lookback=args.lookback,
                ),
                logger=logging.getLogger(__name__),
                predictor=predictor,
            )

        if (step_offset % ai_grid.params.update_every == 0) or last_pred is None:
            hist_slice = df.iloc[-args.lookback:]
            last_pred = predictor.predict(hist_slice, ai_grid.params.pred_len)
            pred_meta = ai_grid.apply_prediction(
                last_pred,
                spot,
                skip_update=args.retain_initial_grid and ai_grid.last_pred_low is None,
            )
            log_prediction(
                ai_logger,
                args.symbol,
                ts,
                spot,
                args.lookback,
                args.pred_len,
                hist_slice,
                pred_meta,
            )

        fund_before = ai_grid.strategy.position.fund
        stock_before = ai_grid.strategy.position.stock
        grid_low = ai_grid.strategy.config.low
        grid_high = ai_grid.strategy.config.high

        signal = ai_grid.step(spot)
        if signal in ("BUY", "SELL", "SELL_ALL"):
            order_seq += 1
            qty_delta = ai_grid.strategy.position.stock - stock_before
            status = "dry-run" if args.dry_run else "sent"
            order_id = f"LIVE-{order_seq}"
            if not args.dry_run and abs(qty_delta) > 0:
                resp = client.place_market_order(
                    symbol=args.symbol,
                    side="BUY" if signal == "BUY" else "SELL",
                    quantity=abs(qty_delta),
                    leverage=args.leverage,
                )
                order_id = str(resp.get("data", {}).get("orderId", order_id))
                status = "submitted"
            log_trade(
                ai_logger,
                args.symbol,
                ts,
                spot,
                signal,
                qty_delta,
                order_id,
                fund_before,
                stock_before,
                ai_grid.strategy.position.fund,
                ai_grid.strategy.position.stock,
                ai_grid.pause_buy,
                ai_grid.panic_clear,
                grid_low,
                grid_high,
                mode="weex",
                status=status,
            )

        step_offset += 1
        if args.max_steps and step_offset >= args.max_steps:
            break
        time.sleep(args.poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="WEEX AI-Grid bot runner")
    parser.add_argument("--mode", choices=["paper", "weex"], default="paper", help="Run mode")
    parser.add_argument("--data", type=Path, default=None, help="CSV data for paper mode")
    parser.add_argument("--symbol", default="cmt_btcusdt", help="Trading pair")
    parser.add_argument("--interval", default="1m", help="Kline interval")
    parser.add_argument("--predictor", choices=["naive", "stat", "kronos"], default="stat", help="Predictor type")
    parser.add_argument("--device", default="cpu", help="Kronos device, e.g. cuda:0")
    parser.add_argument("--kronos-model", default="NeoQuasar/Kronos-small", help="Kronos model name")
    parser.add_argument("--kronos-tokenizer", default="NeoQuasar/Kronos-Tokenizer-base", help="Kronos tokenizer")
    parser.add_argument("--predict-samples", type=int, default=3, help="Kronos sampling count")
    parser.add_argument("--grid-num", type=int, default=20, help="Number of grid levels")
    parser.add_argument("--fund-init", type=float, default=1000, help="Strategy initial capital")
    parser.add_argument("--buffer", type=float, default=0.03, help="Prediction boundary buffer percentage")
    parser.add_argument("--recalc-threshold", type=float, default=0.01, help="Grid reset threshold")
    parser.add_argument("--downside-gap", type=float, default=0.03, help="Pause buy trigger ratio")
    parser.add_argument("--panic-clear-pct", type=float, default=0.07, help="Liquidation trigger ratio")
    parser.add_argument("--update-every", type=int, default=4, help="Update prediction every N candles")
    parser.add_argument("--pred-len", type=int, default=24, help="Prediction length")
    parser.add_argument("--lookback", type=int, default=400, help="Historical window for prediction")
    parser.add_argument("--k-stat", type=float, default=1.2, help="Statistical predictor volatility amplification factor")
    parser.add_argument("--init-mode", choices=["data_range", "current_band"], default="data_range", help="Initial range selection mode")
    parser.add_argument("--init-band-pct", type=float, default=0.1, help="Bandwidth percentage for current_band mode")
    parser.add_argument("--retain-initial-grid", action="store_true", help="First prediction doesn't reset grid")
    parser.add_argument("--poll-seconds", type=float, default=3.0, help="Polling interval in seconds")
    parser.add_argument("--max-steps", type=int, default=0, help="Max polling iterations, 0 for infinite")
    parser.add_argument("--dry-run", action="store_true", help="Only print signals, don't place orders")
    parser.add_argument("--leverage", type=int, default=1, help="Leverage multiplier, must be <= 20")
    parser.add_argument("--ai-log-url", default=None, help="AI Log API URL (overrides environment variable)")
    parser.add_argument("--ai-model-version", default=None, help="AI model version (overrides environment variable)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.leverage > 20:
        raise ValueError("Leverage must be <= 20 as per competition rules")

    if args.mode == "paper":
        if args.data is None:
            default_path = Path(__file__).resolve().parent.parent / "data" / "sample.csv"
            if default_path.exists():
                args.data = default_path
            else:
                raise ValueError("Paper mode requires --data or provide data/sample.csv")
        run_paper(args)
    else:
        run_weex(args)


if __name__ == "__main__":
    main()
