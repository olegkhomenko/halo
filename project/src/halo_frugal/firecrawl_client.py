"""Firecrawl map and scrape client. Tests pass a transport; the key stays in memory."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

API_ROOT = "https://api.firecrawl.dev"
MAP_PATH = "/v2/map"
SCRAPE_PATH = "/v2/scrape"
SEARCH_PATH = "/v2/search"

Transport = Callable[[str, dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]
Sleeper = Callable[[float], None]


class FirecrawlError(RuntimeError):
    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


def urllib_transport(url: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return exc.code, parsed


def _links_of(payload: dict[str, Any]) -> list[str]:
    links = payload.get("links") or payload.get("data") or []
    urls: list[str] = []
    for item in links:
        if isinstance(item, str):
            urls.append(item)
        elif isinstance(item, dict) and item.get("url"):
            urls.append(item["url"])
    return urls


class FirecrawlClient:
    def __init__(
        self,
        api_key: str,
        transport: Transport | None = None,
        sleeper: Sleeper | None = None,
    ) -> None:
        if not api_key:
            raise FirecrawlError("FIRECRAWL_API_KEY is empty", attempts=0)
        self._api_key = api_key
        self._transport = transport or urllib_transport
        self._sleep = sleeper or time.sleep

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _post(self, path: str, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        url = API_ROOT + path
        last_message = "no attempt"
        for attempt in range(1, 4):
            try:
                status, payload = self._transport(url, body, self._headers())
            except OSError as exc:
                last_message = str(exc)
                if attempt < 3:
                    self._sleep(2 ** (attempt - 1))
                    continue
                raise FirecrawlError(last_message, attempts=attempt) from exc
            if status == 429:
                last_message = "HTTP 429"
                if attempt < 3:
                    self._sleep(2 ** (attempt - 1))
                    continue
                raise FirecrawlError(last_message, attempts=attempt)
            if status != 200 or not payload.get("success", False):
                raise FirecrawlError(
                    f"Firecrawl {path} returned HTTP {status}",
                    attempts=attempt,
                )
            return payload, attempt
        raise FirecrawlError(last_message, attempts=3)

    def map_url(self, root_url: str) -> tuple[list[str], int]:
        payload, attempts = self._post(
            MAP_PATH,
            {
                "url": root_url,
                "limit": 5000,
                "sitemap": "include",
                "includeSubdomains": False,
            },
        )
        return _links_of(payload), attempts

    def scrape_url(self, page_url: str) -> tuple[dict[str, Any], int]:
        payload, attempts = self._post(
            SCRAPE_PATH,
            {"url": page_url, "formats": ["markdown"], "onlyMainContent": True},
        )
        data = payload.get("data") or {}
        metadata = data.get("metadata") or {}
        status_code = int(metadata.get("statusCode") or 200)
        return {"status_code": status_code, "markdown": data.get("markdown") or ""}, attempts

    def search(self, query: str) -> tuple[dict[str, Any], int, int | None]:
        """POST /v2/search. The caller records the credit hold before this returns."""
        payload, attempts = self._post(SEARCH_PATH, {"query": query, "limit": 5})
        reported = payload.get("creditsUsed")
        if reported is None and isinstance(payload.get("data"), dict):
            reported = payload["data"].get("creditsUsed")
        return payload, attempts, int(reported) if reported is not None else None
