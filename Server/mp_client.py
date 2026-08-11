"""Console client for the MediaPipe rock-paper-scissors WebSocket server."""

from __future__ import annotations

import argparse
import asyncio
import json

from websockets.asyncio.client import connect


async def receive_signals(url: str) -> None:
    """Print only valid RPS protocol type values, reconnecting when needed."""
    while True:
        try:
            async with connect(url) as websocket:
                async for message in websocket:
                    try:
                        signal = json.loads(message).get("type")
                    except (json.JSONDecodeError, AttributeError):
                        continue

                    if str(signal) in {"0", "1", "2", "3"}:
                        print(signal, flush=True)
        except OSError:
            await asyncio.sleep(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print RPS type values received from mp_server.py.")
    parser.add_argument("--url", default="ws://localhost:8000/ws", help="WebSocket server URL.")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(receive_signals(parse_args().url))
