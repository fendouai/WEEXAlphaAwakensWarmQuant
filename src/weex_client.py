import base64
import hashlib
import hmac
import json
import time
from typing import Dict, Optional

import requests

class WeexClient:
    def __init__(
        self,
        api_key: str,
        secret_key: str,
        passphrase: str,
        base_url: str = "https://api-contract.weex.com",
        ticker_endpoint: Optional[str] = None,
        kline_endpoint: Optional[str] = None,
        order_endpoint: Optional[str] = None,
    ):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.base_url = base_url.rstrip("/")
        self.ticker_endpoint = ticker_endpoint
        self.kline_endpoint = kline_endpoint
        self.order_endpoint = order_endpoint
        
    def _get_signature(self, timestamp, method, request_path, body=""):
        # Prepare the string to sign
        # Standard format: timestamp + method + requestPath + body
        # Note: requestPath includes query parameters if any
        message = f"{timestamp}{method.upper()}{request_path}{body}"
        
        # Handle Secret Key (Hex vs Base64)
        # Given secret "6952..." (64 chars) is Hex.
        try:
            # Attempt to treat as Hex
            key = bytes.fromhex(self.secret_key)
        except ValueError:
            # Fallback to treating as raw string or base64 if needed
            # For now, assume Hex as observed
            key = self.secret_key.encode('utf-8')
            
        signature = hmac.new(key, message.encode('utf-8'), hashlib.sha256).digest()
        return base64.b64encode(signature).decode('utf-8')

    def _request(self, method, endpoint, params=None, data=None):
        url = f"{self.base_url}{endpoint}"
        timestamp = str(int(time.time() * 1000))
        
        # Build Query String for GET
        request_path = endpoint
        body = ""
        if method.upper() == "GET" and params:
            query_string = "&".join([f"{k}={v}" for k, v in params.items()])
            request_path = f"{endpoint}?{query_string}"
            url = f"{self.base_url}{request_path}"
        elif data:
            body = json.dumps(data)
            
        signature = self._get_signature(timestamp, method, request_path, body)
        
        headers = {
            "ACCESS-KEY": self.api_key,
            "ACCESS-SIGN": signature,
            "ACCESS-PASSPHRASE": self.passphrase,
            "ACCESS-TIMESTAMP": timestamp,
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        
        try:
            response = requests.request(method, url, headers=headers, data=body, timeout=10)
            return {
                "status": response.status_code,
                "data": response.json() if response.content else {},
                "text": response.text,
            }
        except Exception as e:  # noqa: BLE001
            return {"status": 0, "error": str(e)}

    def get_account_assets(self):
        # Endpoint: /capi/v2/account/accounts (Futures)
        return self._request("GET", "/capi/v2/account/accounts")

    def get_server_time(self):
        return self._request("GET", "/api/v1/public/time")

    def get_ticker(self, symbol: str, endpoint: Optional[str] = None) -> Dict:
        endpoint = endpoint or self.ticker_endpoint
        if not endpoint:
            raise ValueError("WEEX ticker endpoint is not configured")
        return self._request("GET", endpoint, params={"symbol": symbol})

    def get_klines(
        self,
        symbol: str,
        interval: str = "1m",
        limit: int = 200,
        endpoint: Optional[str] = None,
    ) -> Dict:
        endpoint = endpoint or self.kline_endpoint
        if not endpoint:
            raise ValueError("WEEX kline endpoint is not configured")
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        return self._request("GET", endpoint, params=params)

    def place_order(self, order_payload: Dict, endpoint: Optional[str] = None) -> Dict:
        endpoint = endpoint or self.order_endpoint
        if not endpoint:
            raise ValueError("WEEX order endpoint is not configured")
        return self._request("POST", endpoint, data=order_payload)

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        leverage: Optional[int] = None,
        reduce_only: Optional[bool] = None,
        client_order_id: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> Dict:
        payload: Dict = {
            "symbol": symbol,
            "side": side,
            "type": "market",
            "size": quantity,
        }
        if leverage is not None:
            payload["leverage"] = leverage
        if reduce_only is not None:
            payload["reduceOnly"] = reduce_only
        if client_order_id:
            payload["clientOrderId"] = client_order_id
        return self.place_order(payload, endpoint=endpoint)

