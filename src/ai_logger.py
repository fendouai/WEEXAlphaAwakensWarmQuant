import json
import logging
import time
from typing import Any, Dict, Optional

import requests


class AILogger:
    """
    AI Log sender for the WEEX AI Wars requirement.

    If AI_LOG_URL is not provided, logs are printed to stdout so the user can
    still verify the payload locally.
    """

    def __init__(
        self,
        model_version: str,
        ai_log_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 10.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.model_version = model_version
        self.ai_log_url = ai_log_url
        self.api_key = api_key
        self.timeout = timeout
        self.session = session or requests.Session()
        self.logger = logging.getLogger(__name__)

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: Dict[str, Any]) -> None:
        if not self.ai_log_url:
            print(f"[AI LOG] {json.dumps(payload, ensure_ascii=False)}")
            return
        try:
            resp = self.session.post(
                self.ai_log_url,
                headers=self._headers(),
                data=json.dumps(payload),
                timeout=self.timeout,
            )
            if resp.status_code >= 400:
                self.logger.warning(
                    "AI log request failed: status=%s text=%s", resp.status_code, resp.text
                )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("AI log request error: %s", exc)

    def log_decision(
        self,
        input_data: Dict[str, Any],
        output_signal: Dict[str, Any],
        order_details: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = {
            "timestamp": time.time(),
            "event": "decision",
            "model_version": self.model_version,
            "input_data": input_data,
            "output_signal": output_signal,
            "order_execution_details": order_details,
        }
        if meta:
            payload["meta"] = meta
        self._post(payload)

    def log_execution(self, order_details: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "timestamp": time.time(),
            "event": "execution",
            "model_version": self.model_version,
            "input_data": {},
            "output_signal": {},
            "order_execution_details": order_details,
        }
        if meta:
            payload["meta"] = meta
        self._post(payload)

