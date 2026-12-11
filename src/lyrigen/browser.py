"""Marionette client: drive the user's Firefox so searches load in the
EXISTING YouTube tab instead of piling up new ones.

Wire protocol (v3, read straight from Firefox's server.sys.mjs /
message.sys.mjs): every packet is `len:JSON` where JSON is a
four-element array —
    command  [0, messageID, name, params]
    response [1, messageID, error|null, result]
The greeting is a length-prefixed raw object. (Objects as commands are
silently unmarshal-rejected — that one cost an afternoon once.)

Requires Firefox launched with --marionette (port 2828). Everything
here degrades: connection refused or no matching tab -> the caller
falls back to opening a new tab.
"""

from __future__ import annotations

import json
import socket

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 2828

_IS_PLAYING_SCRIPT = (
    "return Array.from(document.querySelectorAll('video'))"
    ".some(v => !v.paused);"
)


class MarionetteError(RuntimeError):
    """Marionette answered with a protocol error."""


class _Conn:
    def __init__(self, host: str, port: int, timeout: float):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._mid = 0
        self.greeting = self._recv()

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _recv(self) -> object:
        header = b""
        while b":" not in header:
            chunk = self.sock.recv(1)
            if not chunk:
                raise MarionetteError("connection closed")
            header += chunk
        length = int(header.split(b":")[0])
        body = b""
        while len(body) < length:
            chunk = self.sock.recv(length - len(body))
            if not chunk:
                raise MarionetteError("connection closed mid-packet")
            body += chunk
        return json.loads(body)

    def command(self, name: str, params: dict | None = None) -> object:
        self._mid += 1
        packet = json.dumps([0, self._mid, name, params or {}])
        self.sock.sendall(f"{len(packet)}:{packet}".encode())
        reply = self._recv()
        if not isinstance(reply, list) or len(reply) < 4:
            raise MarionetteError(f"bad reply shape: {reply!r}")
        if reply[2] is not None:
            raise MarionetteError(
                f"{name}: {json.dumps(reply[2])[:200]}"
            )
        return reply[3]


def navigate_tab(
    url: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout: float = 10.0,
) -> str | None:
    """Navigate an existing tab to url.

    Prefers the YouTube tab that is currently PLAYING (the music tab),
    then any youtube.com/watch tab, then any youtube.com tab. Returns
    the chosen tab's previous URL, or None when no suitable tab exists.
    Raises socket.error / MarionetteError when Marionette is unusable —
    callers should fall back to a new tab then.
    """
    conn = _Conn(host, port, timeout)
    try:
        conn.command("WebDriver:NewSession", {"capabilities": {}})
        handles = conn.command("WebDriver:GetWindowHandles")
        if not isinstance(handles, list):
            return None

        best: tuple[int, str] | None = None   # (rank, handle)
        for handle in handles:
            try:
                conn.command("WebDriver:SwitchToWindow",
                             {"handle": handle, "focus": False})
                current = conn.command("WebDriver:GetCurrentURL")
            except MarionetteError:
                continue
            current = str(current.get("value") or "") if isinstance(current, dict) else str(current)
            if "youtube.com" not in current:
                continue
            rank = 1
            if "/watch" in current:
                rank = 2
                try:
                    res = conn.command("WebDriver:ExecuteScript", {
                        "script": _IS_PLAYING_SCRIPT, "args": [],
                    })
                    if isinstance(res, dict) and res.get("value"):
                        rank = 3   # the live music tab
                except MarionetteError:
                    pass
            if best is None or rank > best[0]:
                best = (rank, handle)

        if best is None:
            return None
        conn.command("WebDriver:SwitchToWindow",
                     {"handle": best[1], "focus": True})
        previous = conn.command("WebDriver:GetCurrentURL")
        conn.command("WebDriver:Navigate", {"url": url})
        if isinstance(previous, dict):
            return str(previous.get("value") or "")
        return str(previous or "")
    finally:
        conn.close()
