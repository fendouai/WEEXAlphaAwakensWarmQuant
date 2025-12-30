# Strategy Documentation

## 1. Introduction
The core of AI-Grid is: using AI-predicted price ranges to drive grid boundaries and risk switches, thereby determining "whether to buy, whether to sell, whether to liquidate all positions". The underlying logic is based on classic grid rules, with buy/sell trigger ranges dynamically updated by AI.

## 2. Three Pillars (Principle Layer)
1) **Prediction-Driven Range**: The model predicts future price ranges, determining grid upper/lower bounds and trading radius.
2) **Grid Execution Rules**: Price crossing grid levels triggers buy/sell actions, with funds evenly distributed across grid levels.
3) **Risk Constraints**: When predictions show downside risk, buying is paused; in extreme risk scenarios, all positions are forcibly liquidated.

## 3. Trading Flow (Logic Layer)
1) **Data Input**: Read the most recent `lookback` candlesticks.
2) **AI Prediction**: Output high/low/close for the next `pred_len` candlesticks.
3) **Range Update**: Apply `buffer` to predicted range; if change exceeds `recalc_threshold`, update grid boundaries.
4) **Risk Assessment**: If predicted low point drops beyond threshold, trigger `pause_buy` or `panic_clear`.
5) **Trade Trigger**: Price crossing grid levels → BUY/SELL/SELL_ALL.

## 4. Trading Rules (Detail Layer)
### 4.1 Grid Initialization
- `grid_num=20`: Default 20 grid levels.
- Initial range selection:
  - `data_range`: Use min/max from historical window.
  - `current_band`: Current price ± `init_band_pct` symmetric bandwidth.

### 4.2 Buy/Sell Rules
- Price drops below a grid level → **BUY**.
- Price rises above a grid level → **SELL**.
- Fund allocation per grid: `fund_init / (grid_num / 2)`.

### 4.3 Dynamic Range Update
- Predict high/low/close → Calculate `pred_low/pred_high/pred_mid`.
- Apply `buffer` to get target range `target_low/target_high`.
- Update grid when range change ratio exceeds `recalc_threshold`.

### 4.4 Risk Control
- `pause_buy`: Predicted low point relative to current price drops ≥ `downside_gap`.
- `panic_clear`: Predicted low point relative to current price drops ≥ `panic_clear_pct`, liquidate all and reset buy counter.

## 5. Key Parameters (For Review)
- `grid_num`: Number of grid levels.
- `fund_init`: Initial capital.
- `buffer`: Prediction range buffer coefficient.
- `recalc_threshold`: Grid reset threshold.
- `downside_gap`: Pause buy threshold.
- `panic_clear_pct`: Liquidation threshold.
- `update_every`: Prediction refresh frequency.
- `pred_len`: Prediction length.
- `lookback`: Historical window length.

## 6. Output and Execution
- Backtest entry: `src/backtest_ai_grid.py` (logs + HTML charts).
- Runtime entry: `src/run_bot.py` (paper / WEEX mode).  
