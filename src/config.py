from __future__ import annotations

from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass
class Settings:
    weex_api_key: str | None
    weex_secret_key: str | None
    weex_passphrase: str | None
    weex_base_url: str
    weex_ticker_endpoint: str | None
    weex_kline_endpoint: str | None
    weex_order_endpoint: str | None
    ai_log_url: str | None
    ai_log_api_key: str | None
    ai_log_timeout: float
    ai_model_version: str


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        weex_api_key=os.getenv("WEEX_API_KEY"),
        weex_secret_key=os.getenv("WEEX_SECRET_KEY"),
        weex_passphrase=os.getenv("WEEX_PASSPHRASE"),
        weex_base_url=os.getenv("WEEX_BASE_URL", "https://api-contract.weex.com"),
        weex_ticker_endpoint=os.getenv("WEEX_TICKER_ENDPOINT"),
        weex_kline_endpoint=os.getenv("WEEX_KLINE_ENDPOINT"),
        weex_order_endpoint=os.getenv("WEEX_ORDER_ENDPOINT"),
        ai_log_url=os.getenv("AI_LOG_URL"),
        ai_log_api_key=os.getenv("AI_LOG_API_KEY"),
        ai_log_timeout=_get_env_float("AI_LOG_TIMEOUT", 10.0),
        ai_model_version=os.getenv("AI_MODEL_VERSION", "kronos-grid-v1.0.0"),
    )
