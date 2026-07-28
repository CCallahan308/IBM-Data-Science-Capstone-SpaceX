"""Resilient HTTP helpers shared by the data-collection stages.

Remote sources for this project have proven flaky: the community SpaceX API sits
behind Cloudflare and intermittently returns 5xx, and the IBM course bucket has moved
paths at least once. Everything here retries with backoff and caches to disk, so a
re-run costs nothing and a transient failure does not kill the pipeline.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from config import DATA

USER_AGENT = "ibm-ds-capstone/1.0"
RETRY_STATUS = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525}


class FetchError(RuntimeError):
    """Raised when a URL cannot be retrieved after all retries."""


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def get(url: str, *, retries: int = 4, timeout: int = 60,
        sess: requests.Session | None = None) -> requests.Response:
    """GET with exponential backoff on transient status codes and network errors."""
    s = sess or session()
    last = ""
    for attempt in range(1, retries + 1):
        try:
            r = s.get(url, timeout=timeout)
            if r.status_code in RETRY_STATUS:
                last = f"HTTP {r.status_code}"
            elif not r.ok:
                # 404 and friends will not improve with retries.
                raise FetchError(f"HTTP {r.status_code} for {url}")
            else:
                return r
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {str(exc)[:120]}"

        if attempt < retries:
            wait = 2 ** attempt
            print(f"    {last} — retry {attempt}/{retries - 1} in {wait}s")
            time.sleep(wait)

    raise FetchError(f"{url} failed after {retries} attempts ({last})")


def cached_csv(url: str, filename: str, *, force: bool = False) -> pd.DataFrame:
    """Download a CSV once into data/, then read from disk on later runs."""
    local: Path = DATA / filename
    if local.exists() and not force:
        print(f"    using cached data/{filename}")
        return pd.read_csv(local)

    print(f"    downloading {filename}")
    r = get(url)
    local.write_bytes(r.content)
    return pd.read_csv(local)
