# Semantic Scholar MCP Server — Academic Paper Search Tools
#
# Provides tools for searching academic papers via the Semantic Scholar API.
# Follows the FastMCP + tenacity retry pattern from serper_mcp_server.py.
#
# Semantic Scholar API docs: https://api.semanticscholar.org/api-docs/

import asyncio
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

SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SEMANTIC_SCHOLAR_BASE_URL = os.environ.get(
    "SEMANTIC_SCHOLAR_BASE_URL", "https://api.semanticscholar.org/graph/v1"
)

# Fields to request from S2 API — abstract is included so LLM can judge relevance
# without a separate scrape step.
PAPER_SEARCH_FIELDS = (
    "paperId,title,abstract,year,authors,venue,citationCount,"
    "fieldsOfStudy,publicationTypes,externalIds,url,"
    "referenceCount,isOpenAccess,openAccessPdf"
)

PAPER_DETAIL_FIELDS = (
    "paperId,title,abstract,year,authors,venue,citationCount,"
    "fieldsOfStudy,publicationTypes,externalIds,url,"
    "referenceCount,citationCount,isOpenAccess,openAccessPdf,"
    "tldr,publicationDate,journal"
)

CITATION_FIELDS = (
    "paperId,title,abstract,year,authors,venue,citationCount,"
    "fieldsOfStudy,externalIds,url,isOpenAccess"
)

# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------

mcp = FastMCP("semantic-scholar-mcp-server")


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _build_headers() -> Dict[str, str]:
    """Build request headers, adding API key if configured."""
    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY
    return headers


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    retry=retry_if_exception_type(
        (aiohttp.ClientError, asyncio.TimeoutError)
    ),
)
async def _s2_get(endpoint: str, params: Dict[str, Any]) -> Dict:
    """GET request to Semantic Scholar API with retry on network errors."""
    headers = _build_headers()
    url = f"{SEMANTIC_SCHOLAR_BASE_URL}/{endpoint}"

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


async def _s2_get_with_rate_retry(
    endpoint: str, params: Dict[str, Any], max_retries: int = 4
) -> Dict:
    """GET with additional rate-limit handling (429 → exponential backoff)."""
    for attempt in range(max_retries):
        try:
            return await _s2_get(endpoint, params)
        except aiohttp.ClientError as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                await asyncio.sleep(wait)
                continue
            raise
    return {"error": "Max retries exceeded", "data": []}


# ---------------------------------------------------------------------------
# Paper formatting helpers
# ---------------------------------------------------------------------------

def _format_paper(p: Dict) -> Dict:
    """Normalize a paper object from S2 API into a consistent structure."""
    authors = [
        a.get("name", "")
        for a in (p.get("authors") or [])
        if a.get("name")
    ]
    external_ids = p.get("externalIds") or {}
    venue_info = p.get("venue") or {}
    venue_name = (
        venue_info.get("name")
        or venue_info.get("displayName")
        or (p.get("journal") or {}).get("name")
    )

    return {
        "paperId": p.get("paperId"),
        "title": p.get("title"),
        "abstract": p.get("abstract"),
        "year": p.get("year"),
        "authors": authors,
        "venue": venue_name,
        "citationCount": p.get("citationCount", 0),
        "referenceCount": p.get("referenceCount"),
        "fieldsOfStudy": p.get("fieldsOfStudy") or [],
        "externalIds": {
            "DOI": external_ids.get("DOI"),
            "ArXiv": external_ids.get("ArXiv"),
            "PubMed": external_ids.get("PubMed"),
        },
        "url": p.get("url"),
        "isOpenAccess": p.get("isOpenAccess"),
        "openAccessPdf": (p.get("openAccessPdf") or {}).get("url"),
        "publicationDate": p.get("publicationDate"),
    }


# ===================================================================
# Tools
# ===================================================================

@mcp.tool()
async def paper_search(
    query: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    fields_of_study: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """Search for academic papers on Semantic Scholar by keyword query.

    This is the PRIMARY tool for finding papers. Returns title, abstract,
    authors, venue, citation count, DOI etc. — enough for LLM to judge
    relevance without a follow-up scrape.

    Args:
        query: Search query string. Supports boolean operators (AND, OR, NOT)
               and phrase search with double quotes.
               Example: "graph neural network" AND attention
        year_start: Filter papers published >= this year (e.g. 2020).
        year_end: Filter papers published <= this year (e.g. 2025).
        fields_of_study: Comma-separated fields (e.g. "Computer Science,Mathematics").
        limit: Number of results (max 100, default 20).
        offset: Pagination offset for subsequent pages.

    Returns:
        JSON string with `total`, `offset`, `next` (offset for next page),
        and `papers` array.
    """
    if not query or not query.strip():
        return json.dumps({"error": "Query is required", "papers": []}, ensure_ascii=False)

    # Build year filter string: "2020-2025" or "2020-" etc.
    year_filter = None
    if year_start is not None or year_end is not None:
        y_start = str(year_start) if year_start is not None else ""
        y_end = str(year_end) if year_end is not None else ""
        year_filter = f"{y_start}-{y_end}"

    params: Dict[str, Any] = {
        "query": query.strip(),
        "limit": min(limit, 100),
        "offset": offset,
        "fields": PAPER_SEARCH_FIELDS,
    }
    if year_filter:
        params["year"] = year_filter
    if fields_of_study:
        params["fieldsOfStudy"] = fields_of_study

    try:
        data = await _s2_get_with_rate_retry("paper/search", params)
        if "error" in data:
            return json.dumps({"error": data["error"], "papers": []}, ensure_ascii=False)

        papers = [_format_paper(p) for p in data.get("data", [])]

        result = {
            "total": data.get("total", 0),
            "offset": data.get("offset", 0),
            "next": data.get("next"),
            "papers": papers,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Search failed: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def paper_search_bulk(
    query: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    limit: int = 100,
) -> str:
    """Bulk search — same as paper_search but higher default limit (max 100).

    Use this when you need a large candidate pool for comprehensive coverage.
    The /paper/search/bulk endpoint orders by relevance and supports larger
    result sets.

    Args:
        query: Search query string.
        year_start: Filter papers published >= this year.
        year_end: Filter papers published <= this year.
        limit: Number of results (max 100, default 100).

    Returns:
        JSON string with `total` and `papers` array.
    """
    if not query or not query.strip():
        return json.dumps({"error": "Query is required", "papers": []}, ensure_ascii=False)

    year_filter = None
    if year_start is not None or year_end is not None:
        y_start = str(year_start) if year_start is not None else ""
        y_end = str(year_end) if year_end is not None else ""
        year_filter = f"{y_start}-{y_end}"

    params: Dict[str, Any] = {
        "query": query.strip(),
        "limit": min(limit, 100),
        "fields": PAPER_SEARCH_FIELDS,
    }
    if year_filter:
        params["year"] = year_filter

    try:
        data = await _s2_get_with_rate_retry("paper/search/bulk", params)
        if "error" in data:
            return json.dumps({"error": data["error"], "papers": []}, ensure_ascii=False)

        papers = [_format_paper(p) for p in data.get("data", [])]

        result = {
            "total": data.get("total", 0),
            "papers": papers,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Bulk search failed: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def get_paper_details(paper_id: str) -> str:
    """Get full metadata for a specific paper by its Semantic Scholar paperId.

    Use this to get detailed information (including TLDR summary if available)
    for a paper you've already identified as relevant.

    Args:
        paper_id: Semantic Scholar paper ID (e.g. "649def34f8be52c8b66281af98ae884c09aef38b")
                  or an external ID in the format "DOI:10.xxx/xxx" or "ArXiv:xxxx.xxxxx".

    Returns:
        JSON string with full paper metadata.
    """
    if not paper_id or not paper_id.strip():
        return json.dumps({"error": "paper_id is required"}, ensure_ascii=False)

    params = {"fields": PAPER_DETAIL_FIELDS}

    try:
        data = await _s2_get_with_rate_retry(f"paper/{paper_id.strip()}", params)
        if "error" in data:
            return json.dumps({"error": data["error"]}, ensure_ascii=False)

        paper = _format_paper(data)
        # Add TLDR if available
        if data.get("tldr"):
            paper["tldr"] = data["tldr"].get("text")
        if data.get("journal"):
            paper["journal"] = data["journal"].get("name")

        return json.dumps(paper, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Failed to get paper details: {str(e)}"},
            ensure_ascii=False,
        )


@mcp.tool()
async def get_paper_citations(
    paper_id: str,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Get papers that CITE the given paper (forward citation search).

    Essential for citation network exploration — finding newer papers that
    build upon a highly relevant seed paper.

    Args:
        paper_id: Semantic Scholar paper ID of the target paper.
        limit: Number of citing papers to return (max 500, default 50).
        offset: Pagination offset.

    Returns:
        JSON string with `offset`, `next`, and `papers` (citing papers) array.
    """
    if not paper_id or not paper_id.strip():
        return json.dumps({"error": "paper_id is required", "papers": []}, ensure_ascii=False)

    params: Dict[str, Any] = {
        "limit": min(limit, 500),
        "offset": offset,
        "fields": CITATION_FIELDS,
    }

    try:
        endpoint = f"paper/{paper_id.strip()}/citations"
        data = await _s2_get_with_rate_retry(endpoint, params)
        if "error" in data:
            return json.dumps({"error": data["error"], "papers": []}, ensure_ascii=False)

        papers = []
        for item in data.get("data", []):
            cp = item.get("citingPaper") or item
            papers.append(_format_paper(cp))

        result = {
            "offset": data.get("offset", 0),
            "next": data.get("next"),
            "papers": papers,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Failed to get citations: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def get_paper_references(
    paper_id: str,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Get papers that the given paper CITES (backward reference search).

    Useful for finding foundational or related earlier work that a relevant
    paper builds upon.

    Args:
        paper_id: Semantic Scholar paper ID of the target paper.
        limit: Number of referenced papers to return (max 500, default 50).
        offset: Pagination offset.

    Returns:
        JSON string with `offset`, `next`, and `papers` (referenced papers) array.
    """
    if not paper_id or not paper_id.strip():
        return json.dumps({"error": "paper_id is required", "papers": []}, ensure_ascii=False)

    params: Dict[str, Any] = {
        "limit": min(limit, 500),
        "offset": offset,
        "fields": CITATION_FIELDS,
    }

    try:
        endpoint = f"paper/{paper_id.strip()}/references"
        data = await _s2_get_with_rate_retry(endpoint, params)
        if "error" in data:
            return json.dumps({"error": data["error"], "papers": []}, ensure_ascii=False)

        papers = []
        for item in data.get("data", []):
            rp = item.get("citedPaper") or item
            papers.append(_format_paper(rp))

        result = {
            "offset": data.get("offset", 0),
            "next": data.get("next"),
            "papers": papers,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Failed to get references: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def get_recommendations(
    paper_id: str,
    limit: int = 20,
) -> str:
    """Get related paper recommendations for a given paper.

    Uses Semantic Scholar's recommendation engine to find papers similar in
    content or topic to the seed paper. Great for discovering papers that
    keyword search might miss.

    Args:
        paper_id: Semantic Scholar paper ID of the seed paper.
        limit: Number of recommendations (max 100, default 20).

    Returns:
        JSON string with `papers` array of recommended papers.
    """
    if not paper_id or not paper_id.strip():
        return json.dumps({"error": "paper_id is required", "papers": []}, ensure_ascii=False)

    params: Dict[str, Any] = {
        "limit": min(limit, 100),
        "fields": PAPER_SEARCH_FIELDS,
    }

    try:
        endpoint = f"paper/{paper_id.strip()}/recommendations"
        # S2 recommendations endpoint is under a different base path
        url = f"https://api.semanticscholar.org/recommendations/v1/papers/forpaper/{paper_id.strip()}"
        headers = _build_headers()
        params_clean = {k: v for k, v in params.items() if k != "fields"}
        # Note: the recommendations endpoint uses a different field format
        params_clean["fields"] = "title,abstract,year,authors,venue,citationCount,externalIds,url,isOpenAccess,paperId"

        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                params=params_clean,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status == 429:
                    await asyncio.sleep(5)
                    async with session.get(
                        url,
                        params=params_clean,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp2:
                        resp2.raise_for_status()
                        data = await resp2.json()
                else:
                    resp.raise_for_status()
                    data = await resp.json()

        papers = []
        raw_papers = data.get("recommendedPapers", data.get("data", []))
        for p in raw_papers:
            papers.append(_format_paper(p))

        return json.dumps({"papers": papers}, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Failed to get recommendations: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


@mcp.tool()
async def search_by_author(
    author_name: str,
    limit: int = 20,
) -> str:
    """Search for papers by an author's name.

    First looks up the author in Semantic Scholar's author database, then
    returns their most cited/recent papers.

    Args:
        author_name: Author name to search for (e.g. "Geoffrey Hinton").
        limit: Number of papers to return (default 20).

    Returns:
        JSON string with `author` info and `papers` array.
    """
    if not author_name or not author_name.strip():
        return json.dumps({"error": "author_name is required", "papers": []}, ensure_ascii=False)

    try:
        # Step 1: Search for author
        author_params = {"query": author_name.strip()}
        author_data = await _s2_get_with_rate_retry("author/search", author_params)

        if "error" in author_data or not author_data.get("data"):
            return json.dumps(
                {"error": f"No author found for '{author_name}'", "papers": []},
                ensure_ascii=False,
            )

        author = author_data["data"][0]
        author_id = author.get("authorId")

        # Step 2: Get papers by this author
        paper_params: Dict[str, Any] = {
            "limit": min(limit, 100),
            "fields": PAPER_SEARCH_FIELDS,
        }
        papers_data = await _s2_get_with_rate_retry(
            f"author/{author_id}/papers", paper_params
        )

        papers = []
        if "data" in papers_data:
            papers = [_format_paper(p) for p in papers_data["data"]]

        result = {
            "author": {
                "authorId": author.get("authorId"),
                "name": author.get("name"),
                "affiliations": author.get("affiliations", []),
                "paperCount": author.get("paperCount"),
                "citationCount": author.get("citationCount"),
                "hIndex": author.get("hIndex"),
            },
            "papers": papers,
        }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps(
            {"error": f"Author search failed: {str(e)}", "papers": []},
            ensure_ascii=False,
        )


# ===================================================================
# Entry point
# ===================================================================

if __name__ == "__main__":
    mcp.run()
