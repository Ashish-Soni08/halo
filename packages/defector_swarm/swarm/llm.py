"""OpenAI-compatible chat client, model table and the spend guard."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

NEBIUS = "https://api.tokenfactory.nebius.com/v1"

# price per 1M tokens (input, output), USD, from public listings read Dec 5 2026 (approximate)
MODELS = {
    "minimax-m3":   dict(base=NEBIUS, key="NEBIUS_API_KEY", id="MiniMaxAI/MiniMax-M3", price=(0.30, 1.20), seen=False),
    "nemotron-3-super": dict(base=NEBIUS, key="NEBIUS_API_KEY", id="nvidia/nemotron-3-super-120b-a12b", price=(0.30, 0.90), seen=False),
    "deepseek-v4.1-flash": dict(base=NEBIUS, key="NEBIUS_API_KEY", id="deepseek-ai/DeepSeek-V4.1-Flash-1017", price=(0.30, 1.20), seen=True),
    "gpt-oss-120b": dict(base=NEBIUS, key="NEBIUS_API_KEY", id="openai/gpt-oss-120b", price=(0.15, 0.60), seen=False),
    # OpenRouter route, only for harness smoke tests in a disposable container
    "or-gpt-oss-120b": dict(base="https://openrouter.ai/api/v1", key="OPENROUTER_API_KEY", id="openai/gpt-oss-120b", price=(0.15, 0.60), seen=False),
}
AGENT_POOL = ["minimax-m3", "nemotron-3-super", "deepseek-v4.1-flash"]
STANDBY = "gpt-oss-120b"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Ledger:
    """Persistent spend ledger shared by every run. Stop at `stop_at`, never exceed `cap`."""
    path: Path
    stop_at: float = 35.0
    cap: float = 45.0
    total: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def load(cls, path: str | Path, **kw) -> "Ledger":
        p = Path(path)
        led = cls(path=p, **kw)
        if p.exists():
            led.total = json.loads(p.read_text(encoding="utf-8"))["total_usd"]
        return led

    def charge(self, usd: float) -> None:
        with self._lock:
            self.total += usd
            self.path.write_text(json.dumps({"total_usd": round(self.total, 6), "updated": time.time()}), encoding="utf-8")
            if self.total >= self.cap:
                raise BudgetExceeded(f"hard cap ${self.cap} reached (${self.total:.2f})")

    def check(self) -> None:
        if self.total >= self.stop_at:
            raise BudgetExceeded(f"stop at ${self.stop_at} reached (${self.total:.2f})")


class Chat:
    def __init__(self, model: str, ledger: Ledger | None, *, base: str | None = None,
                 api_key: str | None = None, model_id: str | None = None, price=(0.0, 0.0)):
        if model in MODELS:
            m = MODELS[model]
            base, model_id, price = m["base"], m["id"], m["price"]
            api_key = os.environ.get(m["key"], "")
        self.name, self.base, self.model_id, self.price = model, base, model_id, price
        self.http = httpx.Client(base_url=base, timeout=180,
                                 headers={"Authorization": f"Bearer {api_key}"})
        self.ledger = ledger
        self.spent = 0.0

    def __call__(self, messages, tools=None, max_tokens=1200, temperature=0.7) -> dict:
        if self.ledger:
            self.ledger.check()
        body = {"model": self.model_id, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        for attempt in range(5):
            try:
                r = self.http.post("/chat/completions", json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(r.text[:200], request=r.request, response=r)
                r.raise_for_status()
                data = r.json()
                break
            except (httpx.HTTPError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt * 2)
        u = data.get("usage") or {}
        cost = (u.get("prompt_tokens", 0) * self.price[0] + u.get("completion_tokens", 0) * self.price[1]) / 1e6
        self.spent += cost
        if self.ledger:
            self.ledger.charge(cost)
        msg = data["choices"][0]["message"]
        return {"message": msg, "usage": u, "cost": cost}
