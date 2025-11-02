"""FinViz universe ingestion helpers for PLQ Autobot."""

import os
import io
import re
import time
import random
import requests
import pandas as pd
from typing import List
from urllib.parse import urlparse, urlunparse

_ALLOWED = re.compile(r"^[A-Z][A-Z0-9.\-]*$")


def _mask_auth(url: str) -> str:
    return re.sub(r"(auth=)[^&]+", r"\1***", url)


def _normalize_filter(filt: str, auth: str) -> str:
    """Accept raw param strings or full URLs. Prefer Elite export if possible."""
    filt = (filt or "").strip().lstrip("&")
    if not filt:
        return ""
    if filt.startswith(("v=", "p=", "s=", "f=")):
        base = "https://elite.finviz.com/export.ashx"
        url = f"{base}?{filt}"
    else:
        url = filt

    parsed = urlparse(url)
    scheme = "https"
    netloc = parsed.netloc or "elite.finviz.com"
    path = parsed.path or "/export.ashx"

    if "screener.ashx" in path and "export.ashx" not in path:
        pass  # leave; HTML fallback will try
    elif "export.ashx" not in path:
        path = "/export.ashx"

    query = parsed.query
    if auth and "auth=" not in query and "export.ashx" in path:
        query = f"{query}&auth={auth}" if query else f"auth={auth}"

    return urlunparse((scheme, netloc, path, "", query, ""))


def _html_to_tickers(html: str) -> List[str]:
    try:
        dfs = pd.read_html(html)
        if not dfs:
            return []
        df = dfs[0]
        for candidate in ("Ticker", "ticker", "Symbol", "symbol"):
            if candidate in df.columns:
                col = candidate
                break
        else:
            col = df.columns[0]
        vals = [str(x).strip().upper() for x in df[col].dropna().tolist()]
        return [t for t in vals if _ALLOWED.match(t)]
    except Exception:
        return []


def fetch_finviz_universe(max_names: int = 50) -> List[str]:
    """
    Pull tickers using FINVIZ_FILTERS (|| separated), FINVIZ_AUTH_TOKEN.
    Dedup, cap at max_names. Logs never leak tokens.
    """
    filt_str = os.getenv("FINVIZ_FILTERS", "").strip()
    auth = os.getenv("FINVIZ_AUTH_TOKEN", "").strip()
    timeout = int(os.getenv("FINVIZ_TIMEOUT", "20"))
    cooldown = int(os.getenv("FINVIZ_COOLDOWN_SEC", "180"))
    sleep_between = float(os.getenv("FINVIZ_SLEEP_BETWEEN", "1.5"))
    user_agent = os.getenv("FINVIZ_USER_AGENT", "PLQBot/1.0")
    per_run_max = int(os.getenv("FINVIZ_PER_RUN_MAX", "2"))

    if not filt_str:
        print("[FINVIZ] Missing FINVIZ_FILTERS")
        return []
    if "export.ashx" in filt_str and not auth:
        print("[FINVIZ] Elite export hinted but FINVIZ_AUTH_TOKEN missing (will try HTML fallback)")

    filters = [f.strip() for f in filt_str.split("||") if f.strip()]
    filters = filters[:per_run_max] if per_run_max > 0 else filters

    sess = requests.Session()
    sess.headers.update({"User-Agent": user_agent})
    all_tickers: List[str] = []
    seen = set()
    last_fetch_file = os.path.join(os.path.dirname(__file__), ".finviz_cache.json")

    def _save_cache(lst: List[str]):
        try:
            import json

            with open(last_fetch_file, "w", encoding="utf-8") as f:
                json.dump(lst, f)
        except Exception:
            pass

    def _load_cache() -> List[str]:
        try:
            import json

            return [t for t in json.load(open(last_fetch_file, "r", encoding="utf-8")) if _ALLOWED.match(t)]
        except Exception:
            return []

    print(f"[FINVIZ] Using {len(filters)} filter(s). Global cap {max_names}; Per-run cap {per_run_max}")

    last_fetch = 0.0

    for i, raw in enumerate(filters, 1):
        now = time.time()
        if now - last_fetch < cooldown and all_tickers:
            print("[FINVIZ] Cooldown active; using cached results")
            break

        url = _normalize_filter(raw, auth)
        if not url:
            continue
        attempts = 0
        while attempts < 4:
            attempts += 1
            try:
                r = sess.get(url, timeout=timeout, allow_redirects=True)
                # Prefer CSV parse if content-type looks right
                tickers: List[str] = []
                if "export.ashx" in url and r.headers.get("Content-Type", "").startswith("text/csv"):
                    df = pd.read_csv(io.StringIO(r.text))
                    col = "Ticker" if "Ticker" in df.columns else ("ticker" if "ticker" in df.columns else None)
                    if col:
                        tickers = [str(x).strip().upper() for x in df[col].astype(str)]
                    else:
                        tickers = _html_to_tickers(r.text)
                else:
                    # Redirects to login or HTML table
                    if r.status_code in (301, 302, 303, 307, 308):
                        print(f"[FINVIZ] Redirect; falling back to HTML parse (filter {i})")
                    r.raise_for_status()
                    tickers = _html_to_tickers(r.text)

                added = 0
                for t in tickers:
                    if _ALLOWED.match(t) and t not in seen:
                        seen.add(t)
                        all_tickers.append(t)
                        added += 1
                    if len(all_tickers) >= max_names:
                        break
                print(f"[FINVIZ] Filter {i}: +{added} (total {len(all_tickers)})")
                last_fetch = time.time()
                break
            except requests.HTTPError as e:
                if getattr(e.response, "status_code", None) in (429, 503):
                    wait = min(30, (2 ** attempts) + random.uniform(0, 1))
                    print(f"[FINVIZ] {e.response.status_code}; backoff {wait:.1f}s...")
                    time.sleep(wait)
                    continue
                print(f"[FINVIZ_ERR] {e} ({_mask_auth(url)})")
                break
            except Exception as e:
                wait = sleep_between + random.random() * 0.5
                print(f"[FINVIZ_ERR] Filter {i}, attempt {attempts}: {e} -> sleep {wait:.2f}s")
                time.sleep(wait)

        if len(all_tickers) < max_names:
            time.sleep(sleep_between + random.random() * 0.5)
        else:
            break

    if all_tickers:
        _save_cache(all_tickers)
    else:
        cache = _load_cache()
        if cache:
            print("[FINVIZ] Using cached tickers")
            all_tickers = cache[:max_names]

    print(f"[FINVIZ] Total unique tickers: {len(all_tickers)}")
    return all_tickers[:max_names]


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    tickers = fetch_finviz_universe(max_names=int(os.getenv("PLQ_UNIVERSE_SIZE", "50")))
    print("Tickers:", tickers)
