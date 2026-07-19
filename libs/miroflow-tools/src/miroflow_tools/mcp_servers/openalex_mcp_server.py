# OpenAlex MCP Server — Academic Paper Search Tools
#
# Provides complementary coverage to Semantic Scholar via the OpenAlex API.
# OpenAlex excels at concept-level filtering and multi-dimensional queries.
#
# OpenAlex API docs: https://docs.openalex.org/

import json
import os
from typing import Any, Dict, List, Optional

import aiohttp
from mcp.server.fastmcp import FastMCP
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OPENALEX_EMAIL = os.environ.get("OPENALEX_EMAIL", "")
OPENALEX_BASE_URL = os.environ.get(
    "OPENALEX_BASE_URL", "https://api.openalex.org"
)

# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------

mcp = FastMCP("openalex-mcp-server")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_headers() -> Dict[str, str]:
    """Build request headers. OpenAlex uses email for polite pool access."""
    headers = {"Accept": "application/json"}
    if OPENALEX_EMAIL:
        headers["User-Agent"] = f"mailto:{OPENALEX_EMAIL}"
    return headers


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    retry=retry_if_exception_type(
        (aiohttp.ClientError, asyncio.TimeoutError)
    ),
)
async def _openalex_get(url: str, params: Dict[str, Any]) -> Dict:
    """GET request to OpenAlex API with retry on network errors."""
    headers = _build_headers()
    async with aiohttp.ClientSession() as session:
        async with session.get(
            url,
            params=params,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status == 429:
                raise aiohttp.ClientError("Rate limited (429)")
            resp.raise_for_status()
            return await resp.json()


async def _openalex_get_with_retry(
    url: str, params: Dict[str, Any], max_retries: int = 4
) -> Dict:
    """GET with rate-limit retry."""
    for attempt in range(max_retries):
        try:
            return await _openalex_get(url, params)
        except aiohttp.ClientError as e:
            if "429" in str(e) and attempt < max_retries - 1:
                import asyncio as _asyncio
                wait = 2 ** (attempt + 1)
                await _asyncio.sleep(wait)
                continue
            raise
    return {"error": "Max retries exceeded"}


def _reconstruct_abstract(inverted_index: Optional[Dict]) -> Optional[str]:
    """Reconstruct plain text abstract from OpenAlex inverted index format.

    OpenAlex stores abstracts as {word: [positions]} — this rebuilds the
    original text so LLM can read it directly.
    """
    if not inverted_index:
        return None

    try:
        # Build a position → word mapping
        word_positions = {}
        for word, positions in inverted_index.items():
            for pos in positions:
                word_positions[pos] = word

        # Sort by position and join
        sorted_words = [
            word_positions[i] for i in sorted(word_positions.keys())
        ]
        return " ".join(sorted_words)
    except Exception:
        # If reconstruction fails, return None rather than crashing
        return None


def _format_openalex_work(w: Dict) -> Dict:
    """Normalize an OpenAlex work object into a consistent structure."""
    # Authors
    authors = []
    for authorship in w.get("authorships") or []:
        author_info = authorship.get("author", {})
        name = author_info.get("displayName", "")
        if name:
            authors.append(name)

    # Venue
    primary_location = w.get("primaryLocation") or {}
    source = primary_location.get("source") or {}
    venue = source.get("displayName")

    # External IDs
    doi = w.get("doi", "")
    # Remove "https://doi.org/" prefix if present
    if doi and doi.startswith("http"):
        doi = doi.replace("https://doi.org/", "")

    # Concepts (topics)
    concepts = []
    for c in w.get("concepts") or []:
        if c.get("score", 0) > 0.3:  # Only high-confidence concepts
            concepts.append({
                "name": c.get("displayName", ""),
                "level": c.get("level", 0),
            })

    # Abstract — reconstruct from inverted index
    abstract_inverted = w.get("abstractInvertedIndex")
    abstract = _reconstruct_abstract(abstract_inverted)

    return {
        "workId": w.get("id"),
        "title": w.get("title"),
        "abstract": abstract,
        "publicationDate": w.get("publicationDate"),
        "year": w.get("publicationYear"),
        "authors": authors,
        "venue": venue,
        "doi": doi,
        "citedByCount": w.get("citedByCount", 0),
        "concepts": concepts,
        "type": w.get("type"),
        "openAccess": w.get("openAccess", {}).get("isOa", False),
        "url": primary_location.get("landingPageUrl"),
    }


# ===================================================================
# Tools
# ===================================================================

@mcp.tool()
async def openalex_search_works(
    query: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    limit: int = 25,
    page: int = 1,
) -> str:
    """Search for academic works on OpenAlex by keyword query.

    OpenAlex provides complementary coverage to Semantic Scholar with
    concept-level metadata. Use this as a SECONDARY search source to
    increase recall.

    Args:
        query: Search query string. Supports boolean AND/OR/NOT.
        year_start: Filter works published >= this year.
        year_end: Filter works published <= this year.
        limit: Number of results per page (max 200, default 25).
        page: Page number for pagination (1-indexed).

    Returns:
        JSON string with `total` count, `page`, `perPage`, and `results` array.
    """
    if not query or not query.strip():
        return json.dumps(
            {"error": "Query is required", "results": []}, ensure_ascii=False
        )

    params: Dict[str, Any] = {
        "search": query.strip(),
        "per_page": min(limit, 200),
        "page": page,
        "sort": "relevance",
        # Select fields to reduce response size
        "select": (
            "id,title,publicationDate,publicationYear,authorships,"
            "primaryLocation,doi,citedByCount,concepts,type,"
            "openAccess,abstractInvertedIndex"
        ),
    }

    # Year filter
    if year_start is not None:
        params["filter"] = params.get("filter", "") + f"fromPublicationDate:{year_start}-01-01,"
    if year_end is not None:
        params["filter"] = params.get("filter", "") + f"toPublicationDate:{year_end}-12-31,"

    # Clean up trailing comma in filter
    if "filter" in params and params["filter"].endswith(","):
        params["filter"] = params["filter"][:-1]
    if "filter" in params and not params["filter"]:
        del params["filter"]

    try:
        data = await _openalex_get_with_retry(f"{OPENALEX_BASE_URL}/works", params)

        if "error" in data:
            return json.dumps(
                {"error": data["error"], "results": []}, ensure_ascii=False
            )

        results = [_format_openalex_work(w) for w in data.get("results", [])]

        meta = data.get("meta", {})
        result = {
            "total": meta.get("count", len(results)),
            "page": meta.get("page", page),
            "perPage": meta.get("perPage", limit),
            "nextPage": page + 1 if len(results) == limit else None,
            "results": results,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"OpenAlex search failed: {str(e)}", "results": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def openalex_get_work(work_id: str) -> str:
    """Get full metadata for a specific OpenAlex work by its ID.

    Args:
        work_id: OpenAlex work ID (e.g. "W2741809807")
                 or full URL "https://api.openalex.org/works/W2741809807".

    Returns:
        JSON string with full work metadata including reconstructed abstract.
    """
    if not work_id or not work_id.strip():
        return json.dumps({"error": "work_id is required"}, ensure_ascii=False)

    # Strip URL prefix if provided
    w_id = work_id.strip()
    if "/" in w_id:
        w_id = w_id.split("/")[-1]

    try:
        data = await _openalex_get_with_retry(f"{OPENALEX_BASE_URL}/works/{w_id}", {})

        if "error" in data:
            return json.dumps({"error": data["error"]}, ensure_ascii=False)

        work = _format_openalex_work(data)

        # Add extra fields for single-work view
        work["referencedWorks"] = (data.get("referencedWorks") or [])[:20]
        work["relatedWorks"] = (data.get("relatedWorks") or [])[:20]

        return json.dumps(work, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Failed to get work: {str(e)}"}, ensure_ascii=False
        )


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    import asyncio

    mcp.run()
