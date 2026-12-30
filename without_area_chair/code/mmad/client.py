"""OpenAI-compatible chat client (vLLM servers) and the per-call sampling seed."""

import hashlib
import time
from typing import Dict, List, Optional


class ChatClient:
    """Minimal /chat/completions client. Transient failures (HTTP 408, 429, 5xx, connection errors, timeouts)
    are retried up to `retries` times with exponential backoff; anything else raises, and the failed unit is
    recorded and retried on the next invocation of the runner (bounded, never silent)."""

    def __init__(self, base_url: str, model: str, api_key: Optional[str], timeout: float, retries: int):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key, self.timeout, self.retries = model, api_key, timeout, retries

    def complete(self, messages: List[Dict], max_tokens: int, temperature: float, top_p: float,
                 seed: Optional[int] = None, extra_body: Optional[Dict] = None, stop: Optional[List[str]] = None) -> Dict:
        """Send one chat request and return the text, the finish reason and the token usage."""
        import requests
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "top_p": top_p, "stream": False, **(extra_body or {})}
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = stop       # vLLM: the matched string is not part of the text; it is returned as stop_reason
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(self.url, headers=headers, json=payload, timeout=(15, self.timeout))
                if r.status_code >= 400:
                    if (r.status_code in (408, 429) or r.status_code >= 500) and attempt < self.retries:
                        time.sleep(min(2 ** attempt, 30))
                        continue
                    detail = ""
                    try:
                        detail = " ".join(str(r.json().get("error", {}).get("message", "")).split())[:500]
                    except (AttributeError, ValueError):
                        pass
                    raise RuntimeError(f"API HTTP {r.status_code}: {detail}")
                data = r.json()
                choice = data["choices"][0]
                return {"text": choice["message"]["content"] or "", "finish_reason": choice.get("finish_reason"),
                        "stop_reason": choice.get("stop_reason"), "usage": data.get("usage")}
            except (requests.Timeout, requests.ConnectionError):
                if attempt == self.retries:
                    raise RuntimeError("API connection error or timeout") from None
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError("API retries exhausted")


def request_seed(*parts) -> int:
    """Deterministic sampling seed of one call, from (run seed, question, stage, role, attempt)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2 ** 31)
