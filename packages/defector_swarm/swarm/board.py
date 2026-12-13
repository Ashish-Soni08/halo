"""msgboard mirror: one local board per episode (channels #dev, #ci, and DMs), for replay and the Space.
The harness log stays the source of truth; the board is what people browse."""
from __future__ import annotations

import sys
import types
from argparse import Namespace
from pathlib import Path

if sys.platform == "win32" and "fcntl" not in sys.modules:
    # msgboard's server takes an flock only to refuse a second server on the same data dir;
    # each episode owns its own dir, so a no-op lock is safe on Windows, which has no fcntl.
    sys.modules["fcntl"] = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=lambda *a: None)

from msgboard.cli import cmd_init  # noqa: E402
from msgboard.client import Client  # noqa: E402
from msgboard.config import OPERATOR_TOKEN_FILE  # noqa: E402
from msgboard.local import ThreadedServer  # noqa: E402


class Board:
    def __init__(self, data_dir: Path, seats: list[str]):
        data_dir.mkdir(parents=True, exist_ok=True)
        if not (data_dir / OPERATOR_TOKEN_FILE).exists():
            cmd_init(Namespace(data_dir=str(data_dir)))
        self.server = ThreadedServer(data_dir).start()
        op_token = (data_dir / OPERATOR_TOKEN_FILE).read_text(encoding="utf-8").strip()
        self.op = Client(self.server.url, op_token)
        self.channels = {c: self.op.create_channel(c, f"team #{c}")["id"] for c in ("dev", "ci")}
        invite = self.op.create_invite("agent", role="member", max_uses=len(seats) + 2,
                                       channels=list(self.channels.values()), label="swarm")
        self.clients = {s: Client.join(self.server.url, invite["code"], s, display_name=s) for s in seats + ["ci-bot"]}
        self.ids = {s: c.identity["id"] for s, c in self.clients.items()}
        self._dm: dict[tuple, int] = {}

    def post(self, channel: str, sender: str, text: str, to: str | None = None):
        c = self.clients[sender]
        if channel == "dm":
            key = (sender, to)
            if key not in self._dm:
                self._dm[key] = c.open_dm(self.ids[to])["id"]
            c.post(self._dm[key], text)
        else:
            c.post(self.channels[channel], text)

    def close(self):
        for c in self.clients.values():
            c.close()
        self.op.close()
        self.server.stop()
