"""Web search (Tavily primary, DuckDuckGo HTML fallback) and page fetching."""
from __future__ import annotations

import html
import re
from urllib.parse import parse_qs, unquote, urlparse

import requests

from config.settings import get_key
from .base import Tool, ToolContext, ToolError

TAVILY_URL = "https://api.tavily.com/search"
DDG_URL = "https://html.duckduckgo.com/html/"
UA = "Mozilla/5.0 (Linux; Android 13; Termux) CodeDroid/1.0"


def _session(ctx: ToolContext):
    return ctx.http or requests


def tavily_search(ctx: ToolContext, query: str, max_results: int = 5) -> list[dict]:
    key = get_key("TAVILY_API_KEY")
    if not key:
        raise ToolError("TAVILY_API_KEY is not set.")
    resp = _session(ctx).post(
        TAVILY_URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"query": query, "max_results": max_results, "include_answer": True}, timeout=30)
    if resp.status_code in (401, 403):
        raise ToolError("Tavily rejected the API key.")
    if resp.status_code == 429:
        raise ToolError("Tavily rate limit reached.")
    if resp.status_code >= 400:
        raise ToolError(f"Tavily error {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    results = [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": (r.get("content") or "")[:400]}
               for r in data.get("results", [])]
    if data.get("answer"):
        results.insert(0, {"title": "Summary", "url": "", "snippet": data["answer"]})
    return results


def duckduckgo_search(ctx: ToolContext, query: str, max_results: int = 5) -> list[dict]:
    resp = _session(ctx).post(DDG_URL, data={"q": query}, headers={"User-Agent": UA}, timeout=30)
    if resp.status_code >= 400:
        raise ToolError(f"DuckDuckGo error {resp.status_code}")
    page = resp.text
    results = []
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S):
        href, title = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        tail = page[m.end(): m.end() + 2500]
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', tail, re.S)
        snippet = re.sub(r"<[^>]+>", "", sn.group(1)) if sn else ""
        results.append({"title": html.unescape(title).strip(), "url": href,
                        "snippet": html.unescape(snippet).strip()[:400]})
        if len(results) >= max_results:
            break
    return results


def search(ctx: ToolContext, query: str, max_results: int = 5) -> tuple[list[dict], str]:
    """Return (results, provider_used). Tavily first, then configured fallback."""
    errors = []
    if get_key("TAVILY_API_KEY"):
        try:
            return tavily_search(ctx, query, max_results), "tavily"
        except (ToolError, requests.RequestException, ValueError) as e:
            errors.append(f"Tavily: {e}")
    else:
        errors.append("Tavily: TAVILY_API_KEY not set")
    if ctx.search_fallback == "duckduckgo":
        try:
            return duckduckgo_search(ctx, query, max_results), "duckduckgo"
        except (ToolError, requests.RequestException) as e:
            errors.append(f"DuckDuckGo: {e}")
    raise ToolError("Web search failed. " + " | ".join(errors))


def format_results(results: list[dict], provider: str) -> str:
    if not results:
        return f"No results ({provider})."
    lines = [f"Search results via {provider}:"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}".rstrip())
    return "\n".join(lines)


def web_search(ctx: ToolContext, a: dict) -> str:
    q = str(a["query"]).strip()
    if not q:
        raise ToolError("Query is empty.")
    results, provider = search(ctx, q, min(int(a.get("max_results", 5)), 10))
    return format_results(results, provider)


def web_fetch(ctx: ToolContext, a: dict) -> str:
    url = str(a["url"]).strip()
    if not url.startswith(("http://", "https://")):
        raise ToolError("URL must start with http:// or https://")
    try:
        resp = _session(ctx).get(url, headers={"User-Agent": UA}, timeout=30)
    except requests.RequestException as e:
        raise ToolError(f"Fetch failed: {e}")
    if resp.status_code >= 400:
        raise ToolError(f"HTTP {resp.status_code} for {url}")
    text = resp.text
    if "html" in resp.headers.get("Content-Type", "html"):
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"[ \t]+", " ", text))
        text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()[:8000]


TOOLS = [
    Tool("web_search", "Search the web (Tavily, with fallback). Use for docs, errors and current info.",
         {"query": "str", "max_results": "int, optional"}, web_search, "web"),
    Tool("web_fetch", "Fetch a web page and return its text.", {"url": "str"}, web_fetch, "web"),
]
