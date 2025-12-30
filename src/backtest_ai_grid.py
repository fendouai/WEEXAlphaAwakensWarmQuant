"""
AI-Grid demo: Invokes Kronos (or simplified/statistical predictor) to generate dynamic grid ranges
and run grid strategy backtesting.

Example (quick runnable, using statistical predictor):
    python src/backtest_ai_grid.py --predictor stat --data data/your.csv

To use Kronos, install dependencies in kronos environment:
    conda activate kronos
    python src/backtest_ai_grid.py --predictor kronos --device cuda:0

    python src/backtest_ai_grid.py \
      --predictor kronos \
      --predict-samples 5 \
      --device cuda:0 \
      --kronos-model NeoQuasar/Kronos-base \
      --kronos-tokenizer NeoQuasar/Kronos-Tokenizer-base \
      --grid-num 20 \
      --fund-init 10000 \
      --buffer 0.03 \
      --recalc-threshold 0.01 \
      --downside-gap 0.03 \
      --panic-clear-pct 0.3 \
      --update-every 4 --pred-len 4 \
      --lookback 24 \
      --init-mode current_band \
      --init-band-pct 0.5 \
      --retain-initial-grid \
      --log-file ai_grid_stat_band.log \
      --html-file ai_grid_4-4.html
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ai_logger import AILogger
from config import load_settings
from strategy import AIGrid, AIGridParams, GridConfig, GridStrategy
from predictor import create_predictor


def load_prices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=1, skip_blank_lines=True)
    df = df.dropna()
    # Sort in chronological order
    df = df.iloc[::-1].reset_index(drop=True)
    return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[],
    )

    project_root = Path(__file__).resolve().parent.parent
    default_data = project_root / "data" / "sample.csv"

    parser = argparse.ArgumentParser(description="AI-Grid demo with dynamic bounds from predictions")
    parser.add_argument("--data", type=Path, default=default_data, help="CSV data path")
    parser.add_argument(
        "--predictor",
        choices=["naive", "stat", "kronos"],
        default="stat",
        help="Predictor type: naive/statistical/kronos",
    )
    parser.add_argument("--device", default="cpu", help="Kronos device, e.g. cuda:0")
    parser.add_argument("--kronos-model", default="NeoQuasar/Kronos-small", help="Kronos model name")
    parser.add_argument("--kronos-tokenizer", default="NeoQuasar/Kronos-Tokenizer-base", help="Kronos tokenizer name")
    parser.add_argument("--symbol", default="cmt_btcusdt", help="Trading pair (for AI Log tagging)")

    parser.add_argument("--grid-num", type=int, default=20, help="Number of grid levels")
    parser.add_argument("--fund-init", type=float, default=10000, help="Initial capital")
    parser.add_argument("--buffer", type=float, default=0.03, help="Prediction boundary buffer percentage")
    parser.add_argument("--recalc-threshold", type=float, default=0.01, help="Grid reset threshold")
    parser.add_argument("--downside-gap", type=float, default=0.03, help="Pause buy trigger ratio")
    parser.add_argument("--panic-clear-pct", type=float, default=0.07, help="Liquidation trigger ratio")
    parser.add_argument("--update-every", type=int, default=4, help="Update prediction every N candles")
    parser.add_argument("--pred-len", type=int, default=24, help="Prediction length")
    parser.add_argument("--lookback", type=int, default=400, help="Historical window for prediction")
    parser.add_argument("--k-stat", type=float, default=1.2, help="Statistical predictor volatility amplification factor")
    parser.add_argument(
        "--init-mode",
        choices=["data_range", "current_band"],
        default="data_range",
        help="Initial range selection: data_range=historical window min/max, current_band=current price ± band",
    )
    parser.add_argument("--init-band-pct", type=float, default=0.1, help="Bandwidth percentage when init-mode=current_band")
    parser.add_argument(
        "--retain-initial-grid",
        action="store_true",
        help="First prediction only does risk assessment, doesn't reset grid range (avoid frequent center drift at start)",
    )
    parser.add_argument("--log-file", type=Path, default=Path("ai_grid.log"), help="Log file path")
    parser.add_argument("--predict-samples", type=int, default=3, help="Kronos inference sampling count for averaging")
    parser.add_argument("--ai-log-url", default=None, help="AI Log API URL (overrides environment variable)")
    parser.add_argument("--ai-model-version", default=None, help="AI model version (overrides environment variable)")
    parser.add_argument(
        "--html-file",
        type=Path,
        default=None,
        help="Backtest result HTML output path (defaults to log file name with .html extension)",
    )
    args = parser.parse_args()
    html_path = Path(args.html_file) if args.html_file else args.log_file.with_suffix(".html")

    # Configure logging to file
    file_handler = logging.FileHandler(args.log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(console)

    settings = load_settings()
    ai_logger = AILogger(
        model_version=args.ai_model_version or settings.ai_model_version,
        ai_log_url=args.ai_log_url or settings.ai_log_url,
        api_key=settings.ai_log_api_key,
        timeout=settings.ai_log_timeout,
    )

    if not args.data.exists():
        raise FileNotFoundError("Backtest data does not exist, specify CSV path with --data")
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

    def compute_bounds(idx: int) -> tuple[float, float]:
        """Calculate current range based on init-mode, using same 'initialization window' rule to reset baseline grid."""
        if args.init_mode == "data_range":
            start = max(0, idx - args.lookback + 1)
            window = prices_df.iloc[start : idx + 1]
            return float(window["Close"].min()), float(window["Close"].max())
        # current_band
        spot_price = float(prices_df["Close"].iloc[idx])
        band = args.init_band_pct
        return spot_price * (1 - band), spot_price * (1 + band)

    # Initial grid boundaries
    init_low, init_high = compute_bounds(args.lookback)
    config = GridConfig(grid_num=args.grid_num, low=init_low, high=init_high, fund_init=args.fund_init)
    ai_grid = AIGrid(
        config,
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

    static_config = GridConfig(
        grid_num=args.grid_num, low=init_low, high=init_high, fund_init=args.fund_init
    )
    static_strategy = GridStrategy(static_config)

    ai_values = []
    base_values = []
    ai_trades = []
    base_trades = []
    grid_events = []
    pending_predictions = []
    completed_predictions = []
    last_pred = None
    order_seq = 0

    for i in range(args.lookback, len(prices_df)):
        price = float(prices_df["Close"].iloc[i])
        ts = prices_df["Date"].iloc[i]
        step_offset = i - args.lookback

        # AI trading
        ai_prev_fund = ai_grid.strategy.position.fund
        ai_prev_stock = ai_grid.strategy.position.stock
        ai_prev_buy_num = ai_grid.strategy.buy_num
        ai_prev_low = ai_grid.strategy.config.low
        ai_prev_high = ai_grid.strategy.config.high
        ai_signal = ai_grid.step(price)
        ai_values.append(ai_grid.strategy.position.value)
        if ai_signal in ("BUY", "SELL", "SELL_ALL"):
            qty = ai_grid.strategy.position.stock - ai_prev_stock
            ai_trades.append(
                {
                    "ts": ts,
                    "price": price,
                    "signal": ai_signal,
                    "qty": qty,
                    "fund": ai_grid.strategy.position.fund,
                    "stock": ai_grid.strategy.position.stock,
                    "value": ai_grid.strategy.position.value,
                }
            )
            order_seq += 1
            side = "BUY" if ai_signal == "BUY" else "SELL"
            ai_logger.log_decision(
                input_data={
                    "symbol": args.symbol,
                    "timestamp": str(ts),
                    "spot": price,
                    "grid_low": ai_prev_low,
                    "grid_high": ai_prev_high,
                    "buy_num": ai_prev_buy_num,
                    "pause_buy": ai_grid.pause_buy,
                    "panic_clear": ai_grid.panic_clear,
                    "fund_before": ai_prev_fund,
                    "stock_before": ai_prev_stock,
                },
                output_signal={
                    "signal": ai_signal,
                    "confidence": 1.0,
                },
                order_details={
                    "order_id": f"SIM-{order_seq}",
                    "mode": "backtest",
                    "symbol": args.symbol,
                    "side": side,
                    "price": price,
                    "quantity": abs(qty),
                    "fund_after": ai_grid.strategy.position.fund,
                    "stock_after": ai_grid.strategy.position.stock,
                    "value_after": ai_grid.strategy.position.value,
                },
            )
            ai_logger.log_execution(
                order_details={
                    "order_id": f"SIM-{order_seq}",
                    "mode": "backtest",
                    "symbol": args.symbol,
                    "side": side,
                    "price": price,
                    "quantity": abs(qty),
                    "status": "filled",
                    "timestamp": str(ts),
                }
            )

        # Baseline trading
        base_prev_stock = static_strategy.position.stock
        base_signal = static_strategy.step(price)
        static_strategy.position.price = price
        static_strategy.position.value = static_strategy.position.stock * price + static_strategy.position.fund
        base_values.append(static_strategy.position.value)
        if base_signal in ("BUY", "SELL"):
            qty = static_strategy.position.stock - base_prev_stock
            base_trades.append(
                {
                    "ts": ts,
                    "price": price,
                    "signal": base_signal,
                    "qty": qty,
                    "fund": static_strategy.position.fund,
                    "stock": static_strategy.position.stock,
                    "value": static_strategy.position.value,
                }
            )

        # Prediction update trigger
        if (step_offset % ai_grid.params.update_every == 0) or last_pred is None:
            hist_slice = prices_df.iloc[i - args.lookback : i + 1]
            last_pred = predictor.predict(hist_slice, ai_grid.params.pred_len)
            spot = float(prices_df["Close"].iloc[i])
            logging.info("[AI Update Trigger] idx=%s ts=%s price=%.2f", i, ts, spot)
            pred_meta = ai_grid.apply_prediction(
                last_pred,
                spot,
                skip_update=args.retain_initial_grid and ai_grid.last_pred_low is None,
            )
            hist_stats = {
                "close_last": float(hist_slice["Close"].iloc[-1]),
                "close_std": float(hist_slice["Close"].std(ddof=0)),
                "low_min": float(hist_slice["Low"].min()),
                "high_max": float(hist_slice["High"].max()),
            }
            ai_logger.log_decision(
                input_data={
                    "symbol": args.symbol,
                    "timestamp": str(ts),
                    "spot": spot,
                    "lookback": args.lookback,
                    "pred_len": args.pred_len,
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
                    "mode": "backtest",
                    "grid_low_prev": pred_meta["prev_low"],
                    "grid_high_prev": pred_meta["prev_high"],
                    "grid_low_new": pred_meta["new_low"],
                    "grid_high_new": pred_meta["new_high"],
                },
                meta={"event": "prediction_update"},
            )
            realize_idx = min(len(prices_df) - 1, i + ai_grid.params.pred_len)
            pred_record = {
                "start_idx": i,
                "start_offset": step_offset,
                "realize_idx": realize_idx,
                "realize_offset": realize_idx - args.lookback,
                "ts": ts,
                "horizon": realize_idx - i,
                **pred_meta,
            }
            pending_predictions.append(pred_record)
            grid_events.append(
                {
                    "ts": ts,
                    "price": spot,
                    "target_low": pred_meta["target_low"],
                    "target_high": pred_meta["target_high"],
                    "pause_buy": pred_meta["pause_buy"],
                    "panic_clear": pred_meta["panic_clear"],
                    "updated": pred_meta["updated"],
                }
            )
            # Baseline grid synchronous adjustment: use same window rule as initialization
            base_low, base_high = compute_bounds(i)
            static_strategy.config.low = base_low
            static_strategy.config.high = base_high
            logging.info(
                "[Baseline Grid Reset] idx=%s ts=%s price=%.2f new_low=%.2f new_high=%.2f (mode=%s)",
                i,
                ts,
                spot,
                base_low,
                base_high,
                args.init_mode,
            )

        # Complete window reconciliation: when reaching prediction end or data end
        for pred in list(pending_predictions):
            if step_offset >= pred["realize_offset"] or i == len(prices_df) - 1:
                actual_slice = prices_df.iloc[pred["start_idx"] + 1 : min(pred["realize_idx"] + 1, len(prices_df))]
                if len(actual_slice) == 0:
                    pending_predictions.remove(pred)
                    continue
                actual_low = float(actual_slice["Low"].min())
                actual_high = float(actual_slice["High"].max())
                actual_mid = float(actual_slice["Close"].mean())
                end_ts = prices_df["Date"].iloc[min(pred["realize_idx"], len(prices_df) - 1)]

                end_offset = min(step_offset, pred["realize_offset"], len(ai_values) - 1)
                ai_start_val = ai_values[pred["start_offset"]]
                base_start_val = base_values[pred["start_offset"]]
                ai_end_val = ai_values[end_offset]
                base_end_val = base_values[end_offset]

                ai_ret_pct = (ai_end_val / ai_start_val - 1) * 100 if ai_start_val else 0.0
                base_ret_pct = (base_end_val / base_start_val - 1) * 100 if base_start_val else 0.0
                excess_ret = ai_ret_pct - base_ret_pct

                pred["actual_low"] = actual_low
                pred["actual_high"] = actual_high
                pred["actual_mid"] = actual_mid
                pred["ai_ret_pct"] = ai_ret_pct
                pred["base_ret_pct"] = base_ret_pct
                pred["excess_ret"] = excess_ret
                pred["end_ts"] = end_ts

                logging.info(
                    "[Prediction Reconciliation] ts=%s horizon=%d pred_low=%.2f real_low=%.2f Δlow=%.2f "
                    "pred_high=%.2f real_high=%.2f Δhigh=%.2f pred_mid=%.2f real_mid=%.2f "
                    "AI_return=%.2f%% Base=%.2f%% Excess=%.2f%% grid:[%.2f, %.2f]->[%.2f, %.2f] pause=%s panic=%s updated=%s",
                    pred["ts"],
                    pred["horizon"],
                    pred["pred_low"],
                    actual_low,
                    actual_low - pred["pred_low"],
                    pred["pred_high"],
                    actual_high,
                    actual_high - pred["pred_high"],
                    pred["pred_mid"],
                    actual_mid,
                    ai_ret_pct,
                    base_ret_pct,
                    excess_ret,
                    pred["prev_low"],
                    pred["prev_high"],
                    pred["new_low"],
                    pred["new_high"],
                    pred["pause_buy"],
                    pred["panic_clear"],
                    pred["updated"],
                )
                completed_predictions.append(pred)
                pending_predictions.remove(pred)

    def calc_metrics(values: list[float]):
        arr = np.array(values, dtype=float)
        if len(arr) == 0:
            return 0.0, 0.0, 0.0
        daily = np.diff(arr) / arr[:-1]
        total_return = arr[-1] / arr[0] - 1
        trading_days = len(arr)
        cagr = (1 + total_return) ** (365 / trading_days) - 1 if trading_days > 0 else 0.0
        running_max = np.maximum.accumulate(arr)
        drawdowns = (running_max - arr) / running_max
        max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0
        std_ret = float(np.std(daily)) if len(daily) else 0.0
        sharpe = float(np.mean(daily) / std_ret * np.sqrt(252)) if std_ret > 0 else 0.0
        return cagr, max_dd, sharpe

    ai_cagr, ai_mdd, ai_sharpe = calc_metrics(ai_values)
    base_cagr, base_mdd, base_sharpe = calc_metrics(base_values)

    if completed_predictions:
        low_mae = float(np.mean([abs(p["actual_low"] - p["pred_low"]) for p in completed_predictions]))
        high_mae = float(np.mean([abs(p["actual_high"] - p["pred_high"]) for p in completed_predictions]))
        mid_mae = float(np.mean([abs(p["actual_mid"] - p["pred_mid"]) for p in completed_predictions]))
        ai_avg = float(np.mean([p["ai_ret_pct"] for p in completed_predictions]))
        base_avg = float(np.mean([p["base_ret_pct"] for p in completed_predictions]))
        excess_avg = float(np.mean([p["excess_ret"] for p in completed_predictions]))
        excess_median = float(np.median([p["excess_ret"] for p in completed_predictions]))
        logging.info(
            "=== Prediction Quality & Return Decomposition === samples=%d low_MAE=%.2f high_MAE=%.2f mid_MAE=%.2f "
            "AI_window_avg_return=%.2f%% baseline_avg=%.2f%% avg_excess=%.2f%% median_excess=%.2f%%",
            len(completed_predictions),
            low_mae,
            high_mae,
            mid_mae,
            ai_avg,
            base_avg,
            excess_avg,
            excess_median,
        )

    ai_final_value = ai_values[-1] if ai_values else 0.0
    base_final_value = base_values[-1] if base_values else 0.0

    logging.info("=== AI-Grid (Dynamic Range) ===")
    logging.info("Trading samples: %s", len(ai_values))
    logging.info("CAGR (Compound Annual Growth Rate): %.2f%%", ai_cagr * 100)
    logging.info("Max Drawdown: %.2f%%", ai_mdd * 100)
    logging.info("Sharpe Ratio: %.2f", ai_sharpe)
    logging.info(
        "Final fund: %.2f, Position: %.6f, Total equity: %.2f",
        ai_grid.strategy.position.fund,
        ai_grid.strategy.position.stock,
        ai_final_value,
    )
    logging.info("Last prediction low/high: %s, %s", ai_grid.last_pred_low, ai_grid.last_pred_high)

    logging.info("=== Baseline Static Grid ===")
    logging.info("CAGR (Compound Annual Growth Rate): %.2f%%", base_cagr * 100)
    logging.info("Max Drawdown: %.2f%%", base_mdd * 100)
    logging.info("Sharpe Ratio: %.2f", base_sharpe)
    logging.info(
        "Final fund: %.2f, Position: %.6f, Total equity: %.2f",
        static_strategy.position.fund,
        static_strategy.position.stock,
        base_final_value,
    )

    # Build interactive HTML report
    sub_df = prices_df.iloc[args.lookback:].reset_index(drop=True)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.72, 0.28],
        subplot_titles=("Price & Trading/Prediction", "Total Equity Curve"),
    )
    fig.add_trace(
        go.Candlestick(
            x=sub_df["Date"],
            open=sub_df["Open"],
            high=sub_df["High"],
            low=sub_df["Low"],
            close=sub_df["Close"],
            name="Candlestick",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )

    def add_trades(trades, name, color, symbol, visible=True):
        if not trades:
            return
        fig.add_trace(
            go.Scatter(
                x=[t["ts"] for t in trades],
                y=[t["price"] for t in trades],
                mode="markers",
                marker=dict(color=color, symbol=symbol, size=7, opacity=0.8, line=dict(width=1, color="#222")),
                name=name,
                customdata=[
                    (t["signal"], t["qty"], t["fund"], t["stock"], t["value"]) for t in trades
                ],
                hovertemplate="Time=%{x}<br>Price=%{y:.2f}<br>Signal=%{customdata[0]} "
                "Quantity=%{customdata[1]:.6f}<br>Fund=%{customdata[2]:.2f} Position=%{customdata[3]:.6f} "
                "Value=%{customdata[4]:.2f}<extra></extra>",
                visible=True if visible else "legendonly",
            ),
            row=1,
            col=1,
        )

    add_trades([t for t in ai_trades if str(t["signal"]).startswith("BUY")], "AI Buy", "#1e88e5", "triangle-up")
    add_trades([t for t in ai_trades if str(t["signal"]).startswith("SELL")], "AI Sell/Liquidate", "#d81b60", "triangle-down")
    add_trades(
        [t for t in base_trades if str(t["signal"]).startswith("BUY")],
        "Baseline Buy",
        "#43a047",
        "circle",
        visible=False,
    )
    add_trades(
        [t for t in base_trades if str(t["signal"]).startswith("SELL")],
        "Baseline Sell",
        "#fb8c00",
        "x",
        visible=False,
    )

    if grid_events:
        fig.add_trace(
            go.Scatter(
                x=[g["ts"] for g in grid_events],
                y=[g["price"] for g in grid_events],
                mode="markers",
                marker=dict(color="#ab47bc", symbol="square", size=7, opacity=0.7, line=dict(width=1, color="#000")),
                name="AI Range Adjustment",
                customdata=[
                    (g["target_low"], g["target_high"], g["updated"], g["pause_buy"], g["panic_clear"])
                    for g in grid_events
                ],
                hovertemplate="Adjustment@%{x}<br>Price=%{y:.2f}<br>Target range=[%{customdata[0]:.2f}, %{customdata[1]:.2f}]"
                "<br>Updated=%{customdata[2]} Pause buy=%{customdata[3]} Clear=%{customdata[4]}<extra></extra>",
                visible="legendonly",
            ),
            row=1,
            col=1,
        )

    # Use semi-transparent bands to show upper/lower bounds of each prediction window, reducing line stacking
    for idx, p in enumerate(completed_predictions):
        start_offset = p["start_offset"]
        end_offset = min(len(sub_df) - 1, p["realize_offset"])
        if start_offset < 0 or start_offset >= len(sub_df):
            continue
        window = sub_df.iloc[start_offset : end_offset + 1]
        if len(window) == 0:
            continue
        x_band = window["Date"].tolist() + window["Date"].tolist()[::-1]
        y_band = [p["pred_high"]] * len(window) + [p["pred_low"]] * len(window)
        fig.add_trace(
            go.Scatter(
                x=x_band,
                y=y_band,
                fill="toself",
                mode="lines",
                line=dict(color="rgba(244, 81, 30, 0.15)"),
                fillcolor="rgba(244, 81, 30, 0.08)",
                name="Prediction Range" if idx == 0 else None,
                hoverinfo="skip",
                showlegend=idx == 0,
            ),
            row=1,
            col=1,
        )

    pred_points_x, pred_points_y, pred_points_cd = [], [], []
    for p in completed_predictions:
        start_offset = p["start_offset"]
        end_offset = min(len(sub_df) - 1, p["realize_offset"])
        if start_offset < 0 or start_offset >= len(sub_df):
            continue
        window = sub_df.iloc[start_offset : end_offset + 1]
        if len(window) == 0:
            continue
        pred_points_x.append(window["Date"].iloc[0])
        pred_points_y.append(window["Close"].iloc[0])
        pred_points_cd.append(
            (
                p["pred_low"],
                p["pred_high"],
                p.get("actual_low"),
                p.get("actual_high"),
                p.get("ai_ret_pct"),
                p.get("base_ret_pct"),
                p.get("excess_ret"),
                p.get("horizon"),
            )
        )

    if pred_points_x:
        fig.add_trace(
            go.Scatter(
                x=pred_points_x,
                y=pred_points_y,
                mode="markers",
                marker=dict(color="#6d4c41", size=9, symbol="diamond", opacity=0.7),
                name="Prediction Window Start",
                customdata=pred_points_cd,
                hovertemplate=(
                    "Prediction start=%{x}<br>pred_low=%{customdata[0]:.2f} pred_high=%{customdata[1]:.2f}"
                    "<br>real_low=%{customdata[2]:.2f} real_high=%{customdata[3]:.2f}"
                    "<br>AI window return=%{customdata[4]:.2f}%% baseline=%{customdata[5]:.2f}%%"
                    "<br>Excess=%{customdata[6]:.2f}%% horizon=%{customdata[7]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # Equity curves
    fig.add_trace(
        go.Scatter(
            x=sub_df["Date"],
            y=ai_values,
            mode="lines",
            name="AI Total Equity",
            line=dict(color="#1e88e5"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub_df["Date"],
            y=base_values,
            mode="lines",
            name="Baseline Total Equity",
            line=dict(color="#8d6e63", dash="dash"),
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title="AI Grid vs Baseline Backtest",
        xaxis_title="Time",
        yaxis_title="Price",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
        template="plotly_white",
    )

    param_dict = {k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in vars(args).items()}
    metrics_html = f"""
    <ul>
      <li>AI CAGR: {ai_cagr*100:.2f}% | Max Drawdown: {ai_mdd*100:.2f}% | Sharpe: {ai_sharpe:.2f}</li>
      <li>Baseline CAGR: {base_cagr*100:.2f}% | Max Drawdown: {base_mdd*100:.2f}% | Sharpe: {base_sharpe:.2f}</li>
    </ul>
    """
    if completed_predictions:
        metrics_html += f"<p>Prediction windows: {len(completed_predictions)} | Avg excess: {excess_avg:.2f}% | Median excess: {excess_median:.2f}%</p>"

    html_body = f"""
    <h1>AI Grid Backtest Report</h1>
    <h2>Backtest Parameters</h2>
    <pre>{json.dumps(param_dict, indent=2, ensure_ascii=False)}</pre>
    <h2>Metrics</h2>
    {metrics_html}
    <h2>Candlesticks & Trading/Prediction</h2>
    {fig.to_html(full_html=False, include_plotlyjs="cdn")}
    """
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>AI Grid Report</title></head><body>{html_body}</body></html>", encoding="utf-8")
    logging.info("HTML report generated: %s", html_path)


if __name__ == "__main__":
    main()
