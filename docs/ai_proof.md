# AI Participation Documentation (Proof of AI)

## 1. Introduction
The AI model is the direct driving factor for trading decisions: predicted price ranges determine grid boundaries and risk switches, which in turn determine whether to buy/sell and whether to liquidate all positions. Without AI output, the strategy cannot perform dynamic grid adjustments and risk control switches.

## 2. Three Pillars (Role Layer)
1) **Prediction Role**: Kronos generates future range predictions (high/low/close).
2) **Decision Role**: Prediction results directly map to grid ranges and risk states (pause_buy/panic_clear).
3) **Evidence Role**: Every prediction update and order is logged in AI Log, forming an auditable evidence chain.

## 3. AI/ML Implementation (Mechanism Layer)
### 3.1 Input
- OHLCV data within the `lookback` window.
- Statistical features (latest close price, volatility, range high/low points).

### 3.2 Output
- Predicted range: `pred_low/pred_high/pred_mid`.
- Target range: `target_low/target_high` (used to update grid).
- Risk switches: `pause_buy`, `panic_clear`.

### 3.3 Decision Mapping
- Predicted range → Dynamic grid boundary updates.
- Risk switches → Buy pause / liquidation triggers.
- Grid signals → BUY/SELL/SELL_ALL.

## 4. Evidence Chain (Mandatory AI Log Reporting)
- **Trigger Points**:
  - Prediction update: Logged immediately after `AIGrid.apply_prediction(...)` execution.
  - Trade execution: Logged for every BUY/SELL/SELL_ALL occurrence.
- **Log Fields**:
  - `model_version`
  - `input_data`
  - `output_signal`
  - `order_execution_details`

## 5. Runtime Configuration
- Set `AI_LOG_URL` and `AI_LOG_API_KEY` in `.env`.
- Default `AI_MODEL_VERSION=kronos-grid-v1.0.0`.  
