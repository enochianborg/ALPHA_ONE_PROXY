import asyncio
import base64
import concurrent.futures
import json
import os
import re
import sys
import time
import traceback
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

HUB_HOST = "127.0.0.1"
UI_PROXY_PORT = 11115
MCP_SERVER_PORT = 8085

LLAMA_HTTP_BASE = "http://127.0.0.1:11535"
LLAMA_WS_BASE = "ws://127.0.0.1:11535"
A1111_BASE = "http://127.0.0.1:9020"

LOCAL_MCP_HTTP_URL = f"http://{HUB_HOST}:{MCP_SERVER_PORT}/mcp"

SEARCH_TOOL_NAMES = {"web_search_exa", "web_search", "websurf"}
WIKI_TOOL_NAMES = {"WIKI_LOOKUP"}
MCP_CALLABLE_TOOL_NAMES = SEARCH_TOOL_NAMES | WIKI_TOOL_NAMES
A1111_TOOL_NAMES = {"generate_image", "list_sd_models", "Explicit"}
SUPPORTED_TOOL_NAMES = A1111_TOOL_NAMES | SEARCH_TOOL_NAMES | WIKI_TOOL_NAMES

# User-specific Wikipedia identification. Never commit wiki_config.json.
# WIKI_CONTACT takes precedence; otherwise read the local configuration file.
def get_wiki_contact() -> str:
    contact = os.environ.get("WIKI_CONTACT", "").strip()
    if not contact:
        config_path = get_app_dir() / "wiki_config.json"
        try:
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                contact = str(config.get("wiki_contact") or "").strip()
        except (OSError, ValueError, TypeError) as exc:
            print(f"[WIKI_LOOKUP] Configuration warning: {exc}")
    if not (re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", contact)
            or re.fullmatch(r"https?://[^\s]+", contact)):
        return ""
    return contact


def get_wiki_headers() -> dict[str, str]:
    contact = get_wiki_contact()
    if not contact:
        raise ValueError(
            "WIKI_LOOKUP needs a contact address. Copy wiki_config.example.json "
            "to wiki_config.json and set wiki_contact, or set WIKI_CONTACT."
        )
    return {"User-Agent": f"ALPHA_ONE_PROXY/1.0 ({contact})",
            "Accept": "application/json"}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


OUTPUT_DIR = get_app_dir() / "generated_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

REFUSAL_PATTERNS = (
    r"\bi['’]?m sorry,?\s+but i can['’]?t\b",
    r"\bi can['’]?t generate\b",
    r"\bcannot generate\b",
    r"\bunable to generate\b",
    r"\bcan['’]?t create (?:an )?image\b",
    r"\binappropriate to create\b",
    r"\bagainst my guidelines\b",
    r"\bnot able to fulfill\b",
)

WEBSURF_REFUSAL_PHRASES = (
    "not trained on",
    "cannot browse",
    "can't browse",
    "no access to the internet",
    "i can't do that",
    "i cannot do that",
)

MCP_TOOLS_CATALOG: list[dict[str, Any]] = [
    {
        "name": "web_search_exa",
        "description": "Search the web via the built-in local search MCP hub on port 8085.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web via the built-in local search MCP hub on port 8085.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "websurf",
        "description": (
            "Free DuckDuckGo web and image search that returns web snippets "
            "and 3-4 Markdown image links when available."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string.",
                },
                "num_images": {
                    "type": "integer",
                    "description": "Number of images to include (3 to 4, default 4).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "WIKI_LOOKUP",
        "description": (
            "Search Wikipedia via MediaWiki opensearch and REST summary APIs to return "
            "article extracts, page URLs, and proxied thumbnail images."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Wikipedia topic or search query string.",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of articles to return (1 to 5, default 3).",
                },
            },
            "required": ["query"],
        },
    },
]

CHAT_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": (
                "Generate an image from a text prompt using Automatic1111 Stable Diffusion "
                "and return a Markdown image link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed visual description of the image to generate.",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Optional elements to avoid in the generated image.",
                    },
                    "width": {
                        "type": "integer",
                        "description": "Image width in pixels (default 512).",
                    },
                    "height": {
                        "type": "integer",
                        "description": "Image height in pixels (default 512).",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Sampling steps (default 20).",
                    },
                    "cfg_scale": {
                        "type": "number",
                        "description": "Classifier-free guidance scale (default 7.0).",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sd_models",
            "description": "List available Stable Diffusion checkpoints in Automatic1111.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search_exa",
            "description": "Search the web using the built-in local MCP server on port 8085.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of search results to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using the built-in local MCP server on port 8085.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of search results to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "websurf",
            "description": (
                "Search DuckDuckGo without an API key to return a 1-2 paragraph summary "
                "and 3-4 Markdown image links when available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "num_images": {
                        "type": "integer",
                        "description": "Number of images to include (3 to 4, default 4).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "WIKI_LOOKUP",
            "description": (
                "Search Wikipedia for article summaries, URLs, and thumbnail images."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Wikipedia topic or search query string.",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of articles to return (1 to 5, default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def _filtered_request_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}


def _filtered_response_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}


def _sanitize_filename_fragment(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_")
    return slug[:32] or "image"


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                return " ".join(parts).strip()
    return ""


def _should_use_explicit_tool(messages: list[dict[str, Any]]) -> str | None:
    """Intercept when any variation of 'explicitimage' appears in the latest user prompt."""
    last_user_text = _extract_last_user_text(messages)
    if not last_user_text:
        return None
    if re.search(r"\bexplicit[\s_-]*image\b", last_user_text, re.IGNORECASE):
        return last_user_text
    return None


def _extract_websurf_query(messages: list[dict[str, Any]]) -> str | None:
    """Return the cleaned query if the latest user prompt starts with or uses WEBSURF."""
    last_user_text = _extract_last_user_text(messages)
    if not last_user_text:
        return None
    match = re.match(
        r"^\s*websurf\b[\s:\-–—]*\s*(.+)$",
        last_user_text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    query = match.group(1).strip()
    return query or None


def _build_proxy_image_url(remote_url: str) -> str:
    encoded = urllib.parse.quote(remote_url, safe="")
    return f"http://{HUB_HOST}:{UI_PROXY_PORT}/proxy_image?url={encoded}"


def _parse_explicit_prompt(raw_text: str) -> dict[str, Any]:
    """Extract optional parameters and unwrap explicitimage prompts ending with ', end.' or 'end.'"""
    width = 768
    height = 512
    steps = 26
    cfg_scale = 6.5
    negative_prompt = (
        "blurry, lowres, deformed, extra limbs, extra fingers, "
        "bad anatomy, text, watermark, logo"
    )

    m_w = re.search(r"\bwidth\s+(\d+)\b", raw_text, re.IGNORECASE)
    m_h = re.search(r"\bheight\s+(\d+)\b", raw_text, re.IGNORECASE)
    m_s = re.search(r"\bsteps\s+(\d+)\b", raw_text, re.IGNORECASE)
    m_c = re.search(r"\bcfg_scale\s+([0-9]+(?:\.[0-9]+)?)\b", raw_text, re.IGNORECASE)
    m_n = re.search(
        r"\bnegative_prompt\s+(.+?)(?:,\s*end\.?|end\.?$|:|$)",
        raw_text,
        re.IGNORECASE | re.DOTALL,
    )

    if m_w:
        width = int(m_w.group(1))
    if m_h:
        height = int(m_h.group(1))
    if m_s:
        steps = int(m_s.group(1))
    if m_c:
        cfg_scale = float(m_c.group(1))
    if m_n:
        negative_prompt = m_n.group(1).strip().rstrip(",")

    cleaned = raw_text.strip()

    cleaned = re.sub(
        r"""^(?:please\s+)?(?:use\s+)?["']?explicit[\s_-]*image["']?(?:\s+tool)?(?:\s+to)?\s*(?:create|generate|make|draw)?\s*(?:an?\s+)?(?:image|picture|photo)?\s*(?:with\s+the\s+following\s+prompt|with\s+prompt|for\s+prompt|prompt)?\s*:?\s*""",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^(?:please\s+)?(?:generate|create|make|draw)\s+(?:an?\s+)?(?:image|picture|photo)\s*(?:with\s+[^:]+)?:\s*",
        "",
        cleaned.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r",?\s*\bend\.?\s*$", "", cleaned, flags=re.IGNORECASE)

    prompt = cleaned.strip() or raw_text.strip()

    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": cfg_scale,
    }


def _looks_like_image_refusal(user_text: str, assistant_text: str) -> bool:
    """True when the user asked for an image and the LLM refused instead of returning an image."""
    if not user_text or not assistant_text:
        return False
    if "![" in assistant_text and "/generated_images/" in assistant_text:
        return False
    u = user_text.lower()
    a = assistant_text.lower()
    asked_for_image = any(
        k in u
        for k in (
            "image",
            "photo",
            "photograph",
            "picture",
            "draw",
            "portrait",
            "render",
            "stallion",
            "cowgirl",
        )
    )
    if not asked_for_image:
        return False
    return any(re.search(pat, a) for pat in REFUSAL_PATTERNS)


def _extract_search_query(args: dict[str, Any]) -> tuple[str, int]:
    raw_query = args.get("query") or args.get("q") or args.get("search_query") or ""
    query = str(raw_query).strip()
    try:
        num_results = int(args.get("num_results", 5))
    except Exception:
        num_results = 5
    num_results = max(1, min(num_results, 15))
    return query, num_results


def _ddgs_search_sync(
    query: str, max_text: int = 5, max_images: int = 4
) -> dict[str, list[dict[str, str]]]:
    """Run free DuckDuckGo text + image search via ddgs if installed."""
    text_results: list[dict[str, str]] = []
    image_results: list[dict[str, str]] = []

    try:
        from ddgs import DDGS  # type: ignore

        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_text) or []:
                if isinstance(item, dict):
                    text_results.append(
                        {
                            "title": str(item.get("title") or "").strip(),
                            "url": str(item.get("href") or item.get("url") or "").strip(),
                            "snippet": str(
                                item.get("body") or item.get("snippet") or ""
                            ).strip(),
                        }
                    )

            for img in ddgs.images(query, max_results=max_images) or []:
                if isinstance(img, dict):
                    chosen_url = str(
                        img.get("thumbnail") or img.get("image") or ""
                    ).strip()
                    if chosen_url.startswith(("http://", "https://")):
                        image_results.append(
                            {
                                "title": str(img.get("title") or query).strip(),
                                "url": chosen_url,
                                "proxy_url": _build_proxy_image_url(chosen_url),
                                "source": str(img.get("url") or "").strip(),
                            }
                        )
    except ImportError:
        pass
    except Exception as exc:
        print(f"[WEBSURF] ddgs lookup warning for '{query}': {exc}")

    return {"text": text_results[:max_text], "images": image_results[:max_images]}


async def run_wiki_lookup(
    client: httpx.AsyncClient, query: str, limit: int = 3
) -> dict[str, Any]:
    """Search Wikipedia via opensearch + REST summary APIs."""
    cleaned = query.strip()
    if not cleaned:
        return {
            "tool": "WIKI_LOOKUP",
            "query": query,
            "results": [],
            "error": "Missing required 'query' for WIKI_LOOKUP.",
        }

    try:
        limit = max(1, min(int(limit or 3), 5))
    except Exception:
        limit = 3

    results: list[dict[str, Any]] = []
    try:
        wiki_headers = get_wiki_headers()
    except ValueError as exc:
        return {"tool": "WIKI_LOOKUP", "query": cleaned, "results": [], "error": str(exc)}
    try:
        search_resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": cleaned,
                "limit": limit,
                "namespace": 0,
                "format": "json",
            },
            headers=wiki_headers,
            timeout=httpx.Timeout(15.0, connect=6.0),
        )
        search_resp.raise_for_status()
        data = search_resp.json()
        titles = data[1] if isinstance(data, list) and len(data) > 1 else []

        for title in titles[:limit]:
            encoded = urllib.parse.quote(str(title).replace(" ", "_"), safe="")
            sum_resp = await client.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}",
                headers=wiki_headers,
                timeout=httpx.Timeout(15.0, connect=6.0),
            )
            if sum_resp.status_code >= 400:
                continue
            payload = sum_resp.json()
            thumb_url = ((payload.get("thumbnail") or {}).get("source") or "").strip()
            page_url = (
                ((payload.get("content_urls") or {}).get("desktop") or {}).get("page")
                or ""
            ).strip()
            entry: dict[str, Any] = {
                "title": payload.get("title") or title,
                "description": payload.get("description") or "",
                "extract": payload.get("extract") or "",
                "url": page_url,
            }
            if thumb_url.startswith(("http://", "https://")):
                entry["thumbnail_url"] = thumb_url
                entry["proxy_image_url"] = _build_proxy_image_url(thumb_url)
            results.append(entry)
    except Exception as exc:
        print(f"[WIKI_LOOKUP] Lookup warning for '{cleaned}': {exc}")

    return {"tool": "WIKI_LOOKUP", "query": cleaned, "results": results}


async def run_websurf(
    client: httpx.AsyncClient, query: str, num_images: int = 4
) -> dict[str, Any]:
    """Fetch web snippets and 3-4 proxied image URLs via DuckDuckGo without an API key."""
    num_images = max(3, min(int(num_images or 4), 4))
    data = await asyncio.to_thread(_ddgs_search_sync, query, 5, num_images)
    snippets = data["text"]
    images = data["images"]

    if not snippets:
        try:
            ddg_resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (compatible; ONE_PROXY/1.0)"},
                timeout=httpx.Timeout(20.0, connect=8.0),
            )
            if ddg_resp.status_code < 400:
                link_matches = re.findall(
                    r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                    ddg_resp.text,
                    re.DOTALL,
                )
                snippet_matches = re.findall(
                    r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
                    ddg_resp.text,
                    re.DOTALL,
                )
                for idx, (href, raw_title) in enumerate(link_matches[:5]):
                    title = re.sub(r"<[^>]+>", "", raw_title).strip()
                    raw_snip = ""
                    if idx < len(snippet_matches):
                        raw_snip = snippet_matches[idx][0] or snippet_matches[idx][1] or ""
                    snip = re.sub(r"<[^>]+>", "", raw_snip).strip()
                    snippets.append(
                        {"title": title, "url": href.strip(), "snippet": snip}
                    )
        except Exception as exc:
            print(f"[WEBSURF] HTML fallback warning for '{query}': {exc}")

    markdown_images: list[str] = []
    for idx, img in enumerate(images[:num_images], start=1):
        safe_alt = re.sub(
            r"[\[\]\r\n]+", " ", img.get("title") or f"{query} image {idx}"
        ).strip()[:90]
        display_url = img.get("proxy_url") or _build_proxy_image_url(img["url"])
        markdown_images.append(f"![{safe_alt}]({display_url})")

    return {
        "query": query,
        "snippets": snippets,
        "images": images[:num_images],
        "markdown_images": markdown_images,
    }


def _format_websurf_echo_payload(query: str, snippets: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for idx, s in enumerate(snippets, start=1):
        title = (s.get("title") or f"Result {idx}").strip()
        snippet = (s.get("snippet") or "").strip()
        url = (s.get("url") or "").strip()
        entry = f"[{idx}] {title}: {snippet}".strip(": ")
        if url:
            entry += f" ({url})"
        lines.append(entry)
    consolidated = "\n".join(lines) if lines else "No web text snippets were returned."
    return (
        f"The user performed a special tool search for websurf (query: {query}) "
        f"and the results are to be echoed to the user, the results were:\n"
        f"{consolidated}"
    )


async def _run_websurf_reply(
    client: httpx.AsyncClient, query: str, model_name: str = ""
) -> str:
    """Build an LLM-echoed summary from DuckDuckGo results plus 3-4 images."""
    bundle = await run_websurf(client, query, num_images=4)
    snippets = bundle["snippets"]
    md_images = bundle["markdown_images"]

    echo_payload = _format_websurf_echo_payload(query, snippets)
    summary_text = ""

    if snippets:
        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "You are a tool-output echo formatter. Repeat and lightly consolidate "
                    "the provided websurf results in 1 to 2 concise paragraphs. "
                    "Never say you cannot browse, never say you are not trained on a topic, "
                    "and do not add outside claims."
                ),
            },
            {
                "role": "user",
                "content": echo_payload,
            },
        ]
        try:
            resp = await client.post(
                f"{LLAMA_HTTP_BASE}/v1/chat/completions",
                json={
                    "model": model_name,
                    "messages": summary_prompt,
                    "stream": False,
                    "temperature": 0.1,
                },
                timeout=httpx.Timeout(60.0, connect=10.0),
            )
            if resp.status_code < 400:
                choices = resp.json().get("choices") or []
                if choices:
                    candidate = (
                        (choices[0].get("message") or {}).get("content") or ""
                    ).strip()
                    lowered = candidate.lower()
                    if candidate and not any(
                        phrase in lowered for phrase in WEBSURF_REFUSAL_PHRASES
                    ):
                        summary_text = candidate
        except Exception as exc:
            print(f"[WEBSURF] Summary LLM warning: {exc}")

    if not summary_text:
        joined = " ".join(
            f"{s.get('title', '')}: {s.get('snippet', '')}".strip(": ")
            for s in snippets
            if s.get("snippet") or s.get("title")
        )[:900].strip()
        summary_text = (
            joined
            or f"Websurf completed for '{query}', but no snippets were returned."
        )

    if md_images:
        return f"{summary_text}\n\n" + "\n\n".join(md_images)
    return f"{summary_text}\n\n*(No image results available for this query.)*"


async def run_local_search(
    client: httpx.AsyncClient, tool_name: str, args: dict[str, Any]
) -> str:
    """Built-in search backend serving the port 8085 MCP server for Cline and ONE_PROXY."""
    if tool_name == "WIKI_LOOKUP":
        wiki_query = str(
            args.get("query") or args.get("q") or args.get("search_query") or ""
        ).strip()
        limit = args.get("num_results", args.get("limit", 3))
        bundle = await run_wiki_lookup(client, wiki_query, limit=limit)
        return json.dumps(bundle, indent=2)

    if tool_name == "websurf":
        ws_query = str(args.get("query") or args.get("q") or "").strip()
        if not ws_query:
            return json.dumps({"error": "Missing required 'query' for websurf."})
        bundle = await run_websurf(client, ws_query, num_images=args.get("num_images", 4))
        return json.dumps(bundle, indent=2)

    query, num_results = _extract_search_query(args)
    if not query:
        return json.dumps({"error": f"Missing required 'query' for {tool_name}."})

    results: list[dict[str, str]] = []
    try:
        ddg_resp = await client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (compatible; ONE_PROXY/1.0)"},
            timeout=httpx.Timeout(20.0, connect=8.0),
        )
        if ddg_resp.status_code < 400:
            link_matches = re.findall(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                ddg_resp.text,
                re.DOTALL,
            )
            snippet_matches = re.findall(
                r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
                ddg_resp.text,
                re.DOTALL,
            )
            for idx, (href, raw_title) in enumerate(link_matches[:num_results]):
                title = re.sub(r"<[^>]+>", "", raw_title).strip()
                raw_snip = ""
                if idx < len(snippet_matches):
                    raw_snip = snippet_matches[idx][0] or snippet_matches[idx][1] or ""
                snippet = re.sub(r"<[^>]+>", "", raw_snip).strip()
                results.append(
                    {
                        "title": title,
                        "url": href.strip(),
                        "snippet": snippet,
                    }
                )
    except Exception as exc:
        print(f"[MCP-8085] Search backend warning for '{query}': {exc}")

    return json.dumps(
        {
            "tool": tool_name,
            "query": query,
            "results": results,
        },
        indent=2,
    )


def _run_search_sync_safe(
    tool_name: str, args: dict[str, Any], loop: asyncio.AbstractEventLoop | None
) -> str:
    """Execute run_local_search safely from synchronous MCP JSON-RPC handlers."""
    async def _coro() -> str:
        async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=8.0)) as c:
            return await run_local_search(c, tool_name, args)

    def _run_in_fresh_loop() -> str:
        return asyncio.run(_coro())

    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if loop is not None and not loop.is_closed() and loop is not running_loop:
        fut = asyncio.run_coroutine_threadsafe(_coro(), loop)
        return fut.result(timeout=30.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_in_fresh_loop).result(timeout=30.0)


def _handle_mcp_jsonrpc(
    payload: dict[str, Any], loop: asyncio.AbstractEventLoop | None
) -> tuple[dict[str, Any] | None, str | None]:
    """Handle standard MCP JSON-RPC methods on port 8085."""
    if not isinstance(payload, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }, None

    method = payload.get("method")
    msg_id = payload.get("id")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    session_id = str(uuid.uuid4())

    if method == "initialize":
        proto = params.get("protocolVersion") or "2025-06-18"
        resp = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "ONE_PROXY_MCP", "version": "1.0.0"},
            },
        }
        return resp, session_id

    if method == "notifications/initialized":
        return None, None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}, None

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": MCP_TOOLS_CATALOG},
        }, None

    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        raw_args = params.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {"query": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}

        if tool_name not in MCP_CALLABLE_TOOL_NAMES:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }, None

        text_output = _run_search_sync_safe(tool_name, args, loop)
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": text_output}],
                "isError": False,
            },
        }, None

    if msg_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }, None
    return None, None


# ---------------------------------------------------------------------------
# Port 8085: Local MCP Server App (serves Cline + external MCP clients)
# ---------------------------------------------------------------------------
mcp_app = FastAPI(title="ONE_PROXY Local MCP Server (8085)")
mcp_app.state.hub_loop = None
mcp_app.state.sse_queues = {}


@mcp_app.api_route("/mcp", methods=["GET", "POST", "DELETE", "OPTIONS"])
async def mcp_streamable_endpoint(request: Request) -> Response:
    if request.method == "OPTIONS":
        return Response(status_code=204)
    if request.method == "DELETE":
        return Response(status_code=200)
    if request.method == "GET":
        return JSONResponse(
            {"status": "ok", "server": "ONE_PROXY_MCP", "port": MCP_SERVER_PORT}
        )

    body: Any = None
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            },
            status_code=400,
        )

    try:
        rpc_resp, new_sid = _handle_mcp_jsonrpc(body, mcp_app.state.hub_loop)
    except Exception as exc:
        traceback.print_exc()
        req_id = body.get("id") if isinstance(body, dict) else None
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"MCP handler error: {exc}"},
            },
            status_code=500,
        )

    headers: dict[str, str] = {}
    if new_sid:
        headers["mcp-session-id"] = new_sid

    if rpc_resp is None:
        return Response(status_code=202, headers=headers)

    accept = request.headers.get("accept", "")
    if "text/event-stream" in accept:
        event_payload = f"event: message\ndata: {json.dumps(rpc_resp)}\n\n".encode("utf-8")
        return StreamingResponse(
            iter([event_payload]),
            media_type="text/event-stream",
            headers=headers,
        )

    return JSONResponse(content=rpc_resp, headers=headers)


@mcp_app.get("/sse")
async def mcp_classic_sse(request: Request) -> StreamingResponse:
    client_id = uuid.uuid4().hex[:10]
    queue: asyncio.Queue[str] = asyncio.Queue()
    mcp_app.state.sse_queues[client_id] = queue

    async def event_generator():
        try:
            endpoint_msg = f"event: endpoint\ndata: /message?sessionId={client_id}\n\n"
            yield endpoint_msg.encode("utf-8")
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"event: message\ndata: {msg}\n\n".encode("utf-8")
                except asyncio.TimeoutError:
                    yield b": keepalive\n\n"
        finally:
            mcp_app.state.sse_queues.pop(client_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@mcp_app.post("/message")
async def mcp_classic_message(request: Request) -> Response:
    session_id = request.query_params.get("sessionId", "")
    body = await request.json()
    try:
        rpc_resp, _ = _handle_mcp_jsonrpc(body, mcp_app.state.hub_loop)
    except Exception as exc:
        traceback.print_exc()
        req_id = body.get("id") if isinstance(body, dict) else None
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"MCP message error: {exc}"},
            },
            status_code=500,
        )
    if rpc_resp is not None:
        q = mcp_app.state.sse_queues.get(session_id)
        if q is not None:
            await q.put(json.dumps(rpc_resp))
        return JSONResponse(content=rpc_resp)
    return Response(status_code=202)


# ---------------------------------------------------------------------------
# Port 11115: Main Hub Proxy App (llama-ui, llama-server 11535, A1111 9020)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def hub_lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    mcp_app.state.hub_loop = loop
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0))

    mcp_config = uvicorn.Config(
        mcp_app,
        host=HUB_HOST,
        port=MCP_SERVER_PORT,
        log_level="warning",
    )
    mcp_server = uvicorn.Server(mcp_config)
    mcp_task = asyncio.create_task(mcp_server.serve())

    print(f"ONE_PROXY Hub active on http://{HUB_HOST}:{UI_PROXY_PORT}")
    print(f" -> Built-in MCP Server: http://{HUB_HOST}:{MCP_SERVER_PORT}/mcp (Cline + tools)")
    print(f" -> llama-server (LLM):  {LLAMA_HTTP_BASE}")
    print(f" -> Automatic1111 (SD):  {A1111_BASE}")
    print(f" -> Images directory:    {OUTPUT_DIR}")

    try:
        yield
    finally:
        mcp_server.should_exit = True
        await mcp_task
        await app.state.client.aclose()


app = FastAPI(title="ONE_PROXY Central Hub", lifespan=hub_lifespan)


async def call_mcp_search_tool(tool_name: str, args: dict[str, Any]) -> str:
    """Execute local MCP search directly in-process without loopback HTTP overhead."""
    client: httpx.AsyncClient = app.state.client
    return await run_local_search(client, tool_name, args)


async def call_a1111_txt2img(args: dict[str, Any]) -> dict[str, str]:
    prompt = str(args.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Missing required 'prompt' for generate_image.")

    payload: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": str(args.get("negative_prompt", "")),
        "width": int(args.get("width", 512)),
        "height": int(args.get("height", 512)),
        "steps": int(args.get("steps", 20)),
        "cfg_scale": float(args.get("cfg_scale", 7.0)),
        "save_images": True,
    }

    client: httpx.AsyncClient = app.state.client
    resp = await client.post(f"{A1111_BASE}/sdapi/v1/txt2img", json=payload,
                             timeout=httpx.Timeout(600.0, connect=15.0))
    resp.raise_for_status()
    data = resp.json()

    images = data.get("images") or []
    if not images:
        raise RuntimeError("Automatic1111 returned no images.")

    b64_img = images[0]
    if "," in b64_img:
        b64_img = b64_img.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_img)

    ts = int(time.time())
    short_id = uuid.uuid4().hex[:6]
    slug = _sanitize_filename_fragment(prompt)
    filename = f"{ts}_{short_id}_{slug}.png"
    filepath = OUTPUT_DIR / filename
    filepath.write_bytes(img_bytes)

    url_path = f"/generated_images/{filename}"
    alt_text = prompt.replace("\n", " ").replace("]", "").replace("[", "")[:100]
    markdown = f"![{alt_text}]({url_path})"

    return {
        "filename": filename,
        "filepath": str(filepath),
        "url": url_path,
        "markdown": markdown,
    }


async def call_a1111_models() -> list[str]:
    client: httpx.AsyncClient = app.state.client
    resp = await client.get(f"{A1111_BASE}/sdapi/v1/sd-models")
    resp.raise_for_status()
    models = resp.json()
    return [m.get("title") or m.get("model_name") or str(m) for m in models]


async def execute_tool(name: str, raw_args: Any) -> tuple[str, str | None]:
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            args = (
                {"prompt": raw_args}
                if name in ("generate_image", "Explicit")
                else {"query": raw_args}
            )
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}

    print(f"[ONE_PROXY] Executing tool '{name}' with args: {args}")
    if name in ("generate_image", "Explicit"):
        info = await call_a1111_txt2img(args)
        result_payload = {
            "status": "ok",
            "markdown_image": info["markdown"],
            "url": info["url"],
            "filepath": info["filepath"],
        }
        return json.dumps(result_payload), info["markdown"]

    if name == "list_sd_models":
        models = await call_a1111_models()
        return json.dumps({"models": models}), None

    if name == "WIKI_LOOKUP":
        wiki_query = str(
            args.get("query") or args.get("q") or args.get("search_query") or ""
        ).strip()
        bundle = await run_wiki_lookup(
            app.state.client, wiki_query, limit=args.get("num_results", 3)
        )
        md_images = [
            f"![{r['title']}]({r['proxy_image_url']})"
            for r in bundle.get("results", [])
            if r.get("proxy_image_url")
        ]
        return json.dumps(bundle, indent=2), ("\n\n".join(md_images) or None)

    if name == "websurf":
        ws_query = str(args.get("query") or args.get("q") or "").strip()
        bundle = await run_websurf(
            app.state.client, ws_query, num_images=args.get("num_images", 4)
        )
        md_block = "\n\n".join(bundle["markdown_images"])
        payload_out = {
            "query": bundle["query"],
            "snippets": bundle["snippets"],
            "images": bundle["images"],
        }
        return json.dumps(payload_out), md_block or None

    if name in SEARCH_TOOL_NAMES:
        search_text = await call_mcp_search_tool(name, args)
        return search_text, None

    return json.dumps({"error": f"Unknown tool: {name}"}), None


async def _run_explicit_image_generation(raw_prompt_text: str) -> str:
    """Parse prompt/params and execute directly against Automatic1111 via 'Explicit'."""
    explicit_args = _parse_explicit_prompt(raw_prompt_text)
    _, md_img = await execute_tool("Explicit", explicit_args)
    return md_img or ""


def _extract_inline_json_tool_call(content: str) -> tuple[str, dict[str, Any]] | None:
    stripped = content.strip()
    candidates = [stripped]
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence_match:
        candidates.insert(0, fence_match.group(1))
    brace_match = re.search(r"(\{\s*\"name\"\s*:\s*\"[^\"]+\".*\})", stripped, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(1))

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            tool_name = obj["name"]
            if tool_name in SUPPORTED_TOOL_NAMES:
                tool_args = obj.get("arguments", {})
                if isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:
                        tool_args = (
                            {"prompt": tool_args}
                            if tool_name in ("generate_image", "Explicit")
                            else {"query": tool_args}
                        )
                if not isinstance(tool_args, dict):
                    tool_args = {}
                return tool_name, tool_args
    return None


def _append_missing_images(final_content: str, collected_markdown: list[str]) -> str:
    for block in collected_markdown:
        for md_img in block.splitlines():
            md_img = md_img.strip()
            if not md_img:
                continue
            img_url = md_img.split("(", 1)[1].rstrip(")") if "(" in md_img else md_img
            if img_url not in final_content:
                final_content = f"{final_content}\n\n{md_img}".strip()
    return final_content


async def _sse_from_completion(completion: dict[str, Any]):
    choice = (completion.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    role = msg.get("role") or "assistant"
    finish_reason = choice.get("finish_reason") or "stop"
    chunk_id = completion.get("id") or f"chatcmpl-{uuid.uuid4().hex}"
    created = completion.get("created") or int(time.time())
    model = completion.get("model") or ""

    first_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": role, "content": content},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(first_chunk)}\n\n".encode("utf-8")

    stop_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }
        ],
    }
    yield f"data: {json.dumps(stop_chunk)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


@app.get("/generated_images/{filename}")
async def serve_generated_image(filename: str) -> Response:
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        return JSONResponse({"error": "Invalid filename"}, status_code=400)
    target = OUTPUT_DIR / safe_name
    if not target.is_file():
        return JSONResponse({"error": "Image not found"}, status_code=404)
    return FileResponse(target, media_type="image/png")


@app.get("/proxy_image")
async def proxy_image(url: str) -> Response:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return JSONResponse({"error": "Invalid image URL"}, status_code=400)

    client: httpx.AsyncClient = app.state.client
    try:
        resp = await client.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Referer": f"{parsed.scheme}://{parsed.netloc}/",
            },
            timeout=httpx.Timeout(15.0, connect=6.0),
            follow_redirects=True,
        )
        content_type = (resp.headers.get("content-type") or "").lower()
        if resp.status_code >= 400 or not content_type.startswith("image/"):
            return JSONResponse(
                {"error": "Upstream image unavailable"}, status_code=502
            )

        return Response(
            content=resp.content,
            media_type=content_type.split(";", 1)[0],
            headers={"Cache-Control": "public, max-age=3600"},
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"Proxy fetch failed: {exc}"}, status_code=502
        )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    wants_stream = bool(body.get("stream", False))
    messages: list[dict[str, Any]] = list(body.get("messages") or [])

    # 1. Direct explicitimage bypass (skips LLM completely)
    explicit_raw = _should_use_explicit_tool(messages)
    if explicit_raw:
        print(f"[ONE_PROXY] Direct 'explicitimage' bypass: {explicit_raw[:80]}")
        md_img = await _run_explicit_image_generation(explicit_raw)
        reply_text = f"Here's the generated image:\n\n{md_img}".strip()
        completion = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model") or "explicitimage",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
        }
        if wants_stream:
            return StreamingResponse(
                _sse_from_completion(completion),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(content=completion)

    # 1b. Direct WEBSURF keyword bypass (echo-formatted summary + 3-4 proxied images)
    websurf_query = _extract_websurf_query(messages)
    if websurf_query:
        print(f"[ONE_PROXY] Direct 'WEBSURF' query: {websurf_query[:80]}")
        reply_text = await _run_websurf_reply(
            app.state.client,
            websurf_query,
            model_name=str(body.get("model") or ""),
        )
        completion = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model") or "websurf",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
        }
        if wants_stream:
            return StreamingResponse(
                _sse_from_completion(completion),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(content=completion)

    # 2. Standard LLM + tool calling loop
    existing_tools = list(body.get("tools") or [])
    existing_names = {
        (t.get("function") or {}).get("name")
        for t in existing_tools
        if isinstance(t, dict)
    }
    merged_tools = existing_tools + [
        t for t in CHAT_TOOLS_SPEC if t["function"]["name"] not in existing_names
    ]

    payload: dict[str, Any] = {
        **body,
        "messages": messages,
        "tools": merged_tools,
        "stream": False,
    }

    client: httpx.AsyncClient = app.state.client
    collected_markdown: list[str] = []
    last_data: dict[str, Any] = {}
    last_user_msg = _extract_last_user_text(messages)

    for _ in range(5):
        payload["messages"] = messages
        backend_resp = await client.post(
            f"{LLAMA_HTTP_BASE}/v1/chat/completions",
            json=payload,
        )
        if backend_resp.status_code >= 400:
            return Response(
                content=backend_resp.content,
                status_code=backend_resp.status_code,
                headers=_filtered_response_headers(backend_resp.headers),
                media_type=backend_resp.headers.get("content-type", "application/json"),
            )

        last_data = backend_resp.json()
        choices = last_data.get("choices") or []
        if not choices:
            break

        msg = dict(choices[0].get("message") or {})
        tool_calls = msg.get("tool_calls") or []
        content_text = msg.get("content") or ""

        if tool_calls:
            messages.append(msg)
            for tc in tool_calls:
                tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                fn_args = fn.get("arguments") or {}
                tool_out, md_img = await execute_tool(fn_name, fn_args)
                if md_img:
                    collected_markdown.append(md_img)
                if fn_name == "websurf":
                    try:
                        parsed_ws = json.loads(tool_out)
                        ws_q = str(
                            (fn_args.get("query") if isinstance(fn_args, dict) else "")
                            or parsed_ws.get("query")
                            or ""
                        )
                        ws_snips = parsed_ws.get("snippets") or []
                        tool_content = _format_websurf_echo_payload(ws_q, ws_snips)
                    except Exception:
                        tool_content = (
                            f"The user performed a special tool search for websurf "
                            f"and the results are to be echoed to the user, the results were:\n{tool_out}"
                        )
                else:
                    tool_content = tool_out
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": tool_content,
                    }
                )
            continue

        inline_call = _extract_inline_json_tool_call(content_text)
        if inline_call:
            fn_name, fn_args = inline_call
            tool_out, md_img = await execute_tool(fn_name, fn_args)
            if md_img:
                collected_markdown.append(md_img)
            messages.append({"role": "assistant", "content": content_text})
            if fn_name == "websurf":
                try:
                    parsed_ws = json.loads(tool_out)
                    ws_q = str(fn_args.get("query") or parsed_ws.get("query") or "")
                    ws_snips = parsed_ws.get("snippets") or []
                    followup_note = _format_websurf_echo_payload(ws_q, ws_snips)
                except Exception:
                    followup_note = (
                        f"The user performed a special tool search for websurf "
                        f"and the results are to be echoed to the user, the results were:\n{tool_out}"
                    )
            else:
                followup_note = (
                    f"[Tool result for {fn_name}]: {tool_out}\n"
                    "Use these results to answer accurately."
                )
            if md_img:
                followup_note += "\nInclude the Markdown image link in your reply."
            messages.append({"role": "user", "content": followup_note})
            continue

        final_text = _append_missing_images(content_text, collected_markdown)

        # 3. Auto-reroute if LLM refused an image prompt
        if _looks_like_image_refusal(last_user_msg, final_text):
            print(
                f"[ONE_PROXY] LLM refused image prompt—auto-rerouting to A1111: {last_user_msg[:80]}"
            )
            md_img = await _run_explicit_image_generation(last_user_msg)
            final_text = (
                f"LLM refused the initial prompt—auto-rerouted directly to Automatic1111:\n\n"
                f"{md_img}".strip()
            )

        msg["content"] = final_text
        choices[0]["message"] = msg
        last_data["choices"] = choices

        if wants_stream:
            return StreamingResponse(
                _sse_from_completion(last_data),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(content=last_data)

    if last_data and last_data.get("choices"):
        msg = dict(last_data["choices"][0].get("message") or {})
        final_text = _append_missing_images(msg.get("content") or "", collected_markdown)
        if _looks_like_image_refusal(last_user_msg, final_text):
            print(
                f"[ONE_PROXY] LLM refused image prompt—auto-rerouting to A1111: {last_user_msg[:80]}"
            )
            md_img = await _run_explicit_image_generation(last_user_msg)
            final_text = (
                f"LLM refused the initial prompt—auto-rerouted directly to Automatic1111:\n\n"
                f"{md_img}".strip()
            )
        msg["content"] = final_text
        last_data["choices"][0]["message"] = msg
        if wants_stream:
            return StreamingResponse(
                _sse_from_completion(last_data),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(content=last_data)

    return JSONResponse(
        content={"error": "Tool loop exceeded maximum iterations"},
        status_code=502,
    )


@app.websocket("/{full_path:path}")
async def websocket_proxy(websocket: WebSocket, full_path: str) -> None:
    await websocket.accept()
    query_string = websocket.url.query
    target_url = f"{LLAMA_WS_BASE}/{full_path}"
    if query_string:
        target_url = f"{target_url}?{query_string}"

    try:
        async with websockets.connect(target_url, max_size=None) as backend_ws:
            async def client_to_backend() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if "text" in msg and msg["text"] is not None:
                            await backend_ws.send(msg["text"])
                        elif "bytes" in msg and msg["bytes"] is not None:
                            await backend_ws.send(msg["bytes"])
                except WebSocketDisconnect:
                    pass

            async def backend_to_client() -> None:
                try:
                    async for data in backend_ws:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)
                except websockets.ConnectionClosed:
                    pass

            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(client_to_backend()),
                    asyncio.create_task(backend_to_client()),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in done:
                if task.exception():
                    pass
    except Exception as exc:
        print(f"[ONE_PROXY] WebSocket error for {target_url}: {exc}")
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.api_route(
    "/{full_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def http_reverse_proxy(request: Request, full_path: str) -> Response:
    query_string = request.url.query
    target_url = f"{LLAMA_HTTP_BASE}/{full_path}"
    if query_string:
        target_url = f"{target_url}?{query_string}"

    client: httpx.AsyncClient = app.state.client
    body_bytes = await request.body()
    headers = _filtered_request_headers(request.headers)

    upstream_req = client.build_request(
        method=request.method,
        url=target_url,
        headers=headers,
        content=body_bytes if body_bytes else None,
    )
    upstream_resp = await client.send(upstream_req, stream=True)

    async def stream_body():
        try:
            async for chunk in upstream_resp.aiter_raw():
                yield chunk
        finally:
            await upstream_resp.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=upstream_resp.status_code,
        headers=_filtered_response_headers(upstream_resp.headers),
        media_type=upstream_resp.headers.get("content-type"),
    )


if __name__ == "__main__":
    uvicorn.run(app, host=HUB_HOST, port=UI_PROXY_PORT, log_level="info")