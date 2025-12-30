# WEEX AI Wars - AI Grid (Kronos)

This repository is the submission version for WEEX AI Wars, containing the Kronos-based AI-Grid strategy implementation, backtesting and execution scripts, with complete AI Log reporting.

## Directory Structure
- `src/`: Strategy and execution code
- `docs/strategy.md`: Trading logic and rules documentation
- `docs/ai_proof.md`: AI participation and logging mechanism documentation
- `data/`: Backtest data placeholder (place your CSV files here)
- `Kronos/`: Kronos submodule

## Installation and Setup
1. Initialize submodule (Kronos):
   ```bash
   git submodule update --init --recursive
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. If using Kronos predictor, install its dependencies in the Kronos environment:
   ```bash
   pip install -r Kronos/requirements.txt
   ```
4. Copy and configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Required fields: `WEEX_API_KEY`, `WEEX_SECRET_KEY`, `WEEX_PASSPHRASE`, `AI_LOG_URL`.

## Backtesting
```bash
python src/backtest_ai_grid.py --data data/your.csv --predictor stat
```
Using Kronos:
```bash
python src/backtest_ai_grid.py --data data/your.csv --predictor kronos --device cuda:0 \
  --kronos-model NeoQuasar/Kronos-small --kronos-tokenizer NeoQuasar/Kronos-Tokenizer-base
```

## Running the Strategy
### Paper Mode (CSV-driven)
```bash
python src/run_bot.py --mode paper --data data/your.csv --predictor stat
```

### WEEX Mode
> Configure WEEX API and endpoint in `.env` (fill in after official API is published).
```bash
python src/run_bot.py --mode weex --symbol cmt_btcusdt --interval 1m --dry-run
```

## AI Log Requirements (Mandatory)
- Every prediction update and trade is reported to `AI_LOG_URL`.
- Log fields include: `model_version`, `input_data`, `output_signal`, `order_execution_details`.
- See `docs/ai_proof.md` for details.

## Notes
- Default leverage is 1x, maximum 20x (competition limit).
- In production, enable `--dry-run` first for verification.
