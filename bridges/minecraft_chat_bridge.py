"""
minecraft_chat_bridge.py — Zero-Alt-Tab Minecraft Chat Bridge for 5mic.

Supports two zero-lag integration modes for Minecraft (Java Edition / Simple Voice Chat):
1. Companion Client-Side Fabric Mod (see `bridges/minecraft_fabric_mod/`):
   Intercepts any chat message starting with `.m ` (e.g. `.m hello im human`), cancels the
   outgoing chat packet so nothing appears in public server chat, and sends the text over
   localhost UDP (`127.0.0.1:9999`) to the 5mic daemon.
2. Universal Log Tailer Bridge (this script — works on Vanilla, Fabric, Forge, Lunar, Prism):
   Monitors `~/.minecraft/logs/latest.log` for local command triggers or singleplayer/client
   markers and immediately dispatches them to `127.0.0.1:9999`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import time
from pathlib import Path
from typing import Optional


def default_minecraft_log_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Windows":
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / ".minecraft" / "logs" / "latest.log"
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "minecraft" / "logs" / "latest.log"
    return Path.home() / ".minecraft" / "logs" / "latest.log"


def send_to_5mic_udp(
    text: str,
    host: str = "127.0.0.1",
    port: int = 9999,
    mode: Optional[str] = None,
) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    payload = json.dumps({"text": text, "mode": mode}).encode("utf-8")
    try:
        sock.sendto(payload, (host, port))
        return True
    except Exception:
        return False
    finally:
        sock.close()


def extract_mimic_command(line: str, prefix: str = ".m ") -> Optional[str]:
    """
    Extract `.m <message>` from a Minecraft client log line or chat line.
    Example matches:
      [CHAT] <Player> .m hello im human
      [FiveMicBridge] .m behind you bro
    """
    idx = line.find(prefix)
    if idx == -1:
        return None
    msg = line[idx + len(prefix) :].strip()
    return msg if msg else None


def tail_minecraft_log(
    log_path: Path,
    prefix: str = ".m ",
    host: str = "127.0.0.1",
    port: int = 9999,
) -> None:
    print(f"[5mic Minecraft Bridge] Watching: {log_path}")
    print(f"[5mic Minecraft Bridge] Trigger prefix: '{prefix}' -> UDP {host}:{port}")

    while not log_path.exists():
        time.sleep(1.0)

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.03)
                continue
            cmd = extract_mimic_command(line, prefix=prefix)
            if cmd:
                print(f'⚡ [Minecraft -> 5mic] "{cmd}"')
                send_to_5mic_udp(cmd, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5mic Minecraft Chat Bridge")
    parser.add_argument("--log", type=str, default=str(default_minecraft_log_path()))
    parser.add_argument("--prefix", type=str, default=".m ")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9999)
    args = parser.parse_args()
    tail_minecraft_log(Path(args.log), prefix=args.prefix, host=args.host, port=args.port)
