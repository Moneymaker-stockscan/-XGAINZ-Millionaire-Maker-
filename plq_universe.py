"""Universe resolution helpers for the PLQ Autobot."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, List

try:  # optional dependency during tests
    from finviz_ingest import fetch_finviz_universe
except Exception:  # pragma: no cover - ingestion helper might not be installed yet
    fetch_finviz_universe = None  # type: ignore

_ALLOWED_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]*$")


def _read_symbols_from_file(path: Path) -> List[str]:
    try:
        data = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [tok.strip().upper() for tok in data.replace("\n", ",").split(",") if _ALLOWED_TICKER.match(tok.strip().upper())]


def _load_cache(cache_path: Path) -> List[str]:
    if not cache_path.exists():
        return []
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [tok for tok in payload if isinstance(tok, str) and _ALLOWED_TICKER.match(tok)]


def _unique(iterable: Iterable[str], limit: int) -> List[str]:
    seen: List[str] = []
    for sym in iterable:
        if sym not in seen and _ALLOWED_TICKER.match(sym):
            seen.append(sym)
        if len(seen) >= limit:
            break
    return seen


def resolve_seed_symbols(base_dir: Path | None = None) -> List[str]:
    """Resolve the seed universe using the shared FinViz ingest helper."""

    base_dir = base_dir or Path(__file__).parent
    cache_path = base_dir / ".finviz_cache.json"
    universe_size = int(os.getenv("PLQ_UNIVERSE_SIZE", "20"))
    universe_source = os.getenv("PLQ_UNIVERSE_SOURCE", "mixed").lower()
    universe_mode = os.getenv("PLQ_TICKERS", "SPY,AAPL,MSFT,NVDA,AMZN,META,TSLA")

    max_names = max(universe_size * 2, 40)
    symbols: List[str] = []

    if fetch_finviz_universe is not None:
        try:
            symbols = fetch_finviz_universe(max_names=max_names)
        except Exception as exc:  # pragma: no cover - network/runtime issues
            print(f"[UNIVERSE] FinViz ingest failed: {exc}")
            symbols = []

    if not symbols and universe_source in {"finviz", "mixed"}:
        symbols = _load_cache(cache_path)

    if not symbols and universe_source in {"file", "mixed"}:
        file_path = universe_mode.split(":", 1)[1].strip() if universe_mode.upper().startswith("FILE:") else "universe.txt"
        symbols = _read_symbols_from_file(base_dir / file_path)

    if not symbols:
        symbols = [tok.strip().upper() for tok in universe_mode.split(",") if tok.strip()]

    for fallback in ("SPY", "QQQ", "AAPL", "NVDA"):
        if fallback not in symbols:
            symbols.append(fallback)

    return _unique(symbols, universe_size)


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    resolved = resolve_seed_symbols(Path.cwd())
    print(f"Resolved {len(resolved)} symbols: {resolved}")
