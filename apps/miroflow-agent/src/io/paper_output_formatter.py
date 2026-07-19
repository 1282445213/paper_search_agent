# Paper Output Formatter — Structured Paper List Output
#
# Replaces the old \boxed{answer} paradigm with structured JSON paper lists.
# Formats ranked papers into the competition-required output format with
# relevance reasons, coverage analysis, and search metadata.

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PaperOutputFormatter:
    """Formats ranked paper results into structured output for evaluation."""

    def format_paper_list(
        self,
        papers: List[Dict],
        query: str,
        search_state: Optional[Dict] = None,
        max_papers: int = 50,
    ) -> Dict[str, Any]:
        """Format ranked papers into the competition output structure.

        Args:
            papers: List of ranked paper dicts with relevanceScore, relevanceReason, etc.
            query: The original user query.
            search_state: Optional search state dict for coverage/metadata.
            max_papers: Maximum papers to include in output.

        Returns:
            Structured dict matching the competition output format.
        """
        # Filter and limit
        relevant = [p for p in papers if p.get("relevanceScore", 0) >= 3]
        top_papers = relevant[:max_papers]

        # Build paper entries
        paper_entries = []
        for rank, paper in enumerate(top_papers, 1):
            entry = {
                "rank": rank,
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
                "venue": paper.get("venue"),
                "doi": self._extract_doi(paper),
                "paperId": paper.get("paperId"),
                "relevanceScore": paper.get("relevanceScore"),
                "relevanceReason": paper.get("relevanceReason", ""),
                "matchedAspects": paper.get("matchedAspects", []),
                "citationCount": paper.get("citationCount", 0),
                "abstract": self._truncate_abstract(paper.get("abstract", "")),
            }
            paper_entries.append(entry)

        # Build coverage analysis
        coverage = self._build_coverage_analysis(
            top_papers, search_state
        )

        # Build output
        output = {
            "query": query,
            "totalFound": len(papers),
            "totalRelevant": len(relevant),
            "papers": paper_entries,
            "coverageAnalysis": coverage,
        }

        # Add search metadata if available
        if search_state:
            output["searchMetadata"] = {
                "totalSearches": search_state.get("searches_executed", 0),
                "searchPhase": search_state.get("phase", "unknown"),
                "dimensionsCovered": search_state.get("dimensions_covered", 0),
                "dimensionsTotal": search_state.get("dimensions_total", 0),
                "uncoveredDimensions": search_state.get("uncovered_dimensions", []),
            }

        return output

    @staticmethod
    def _extract_doi(paper: Dict) -> Optional[str]:
        """Extract DOI from paper metadata."""
        doi = paper.get("doi")
        if doi:
            return doi

        external_ids = paper.get("externalIds") or {}
        doi = external_ids.get("DOI")
        if doi:
            return doi

        return None

    @staticmethod
    def _truncate_abstract(abstract: str, max_len: int = 600) -> str:
        """Truncate abstract for output display."""
        if not abstract:
            return ""
        if len(abstract) <= max_len:
            return abstract
        return abstract[:max_len].rsplit(" ", 1)[0] + "..."

    @staticmethod
    def _build_coverage_analysis(
        papers: List[Dict], search_state: Optional[Dict]
    ) -> Dict[str, Any]:
        """Build coverage analysis from paper matchedAspects."""
        if search_state and search_state.get("coverage"):
            return search_state["coverage"]

        # Build from matchedAspects
        aspect_papers: Dict[str, List[Dict]] = {}
        for paper in papers:
            aspects = paper.get("matchedAspects", [])
            for aspect in aspects:
                if aspect not in aspect_papers:
                    aspect_papers[aspect] = []
                aspect_papers[aspect].append({
                    "title": paper.get("title"),
                    "doi": PaperOutputFormatter._extract_doi(paper),
                })

        coverage = {}
        for aspect, apapers in aspect_papers.items():
            coverage[aspect] = {
                "covered": len(apapers) >= 2,
                "paperCount": len(apapers),
                "paperTitles": [p["title"] for p in apapers[:5]],
            }

        return coverage

    def format_for_evaluation(self, paper_list: Dict) -> List[str]:
        """Extract DOIs from paper list for F1 evaluation.

        Falls back to paperId if DOI is not available.
        """
        ids = []
        for paper in paper_list.get("papers", []):
            doi = paper.get("doi") or paper.get("paperId") or paper.get("title", "")
            if doi:
                ids.append(doi)
        return ids

    @staticmethod
    def parse_paper_list_json(text: str) -> Optional[Dict]:
        """Parse a JSON paper list from LLM output text.

        Handles various LLM output formats:
        - Pure JSON
        - JSON in markdown code block
        - JSON embedded in free text (extracts the first {...})
        """
        if not text:
            return None

        text = text.strip()

        # Try direct JSON parse
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "papers" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
        if match:
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, dict) and "papers" in parsed:
                    return parsed
            except json.JSONDecodeError:
                pass

        # Try finding a JSON object with "papers" key
        match = re.search(r'\{"query"[\s\S]*"papers"[\s\S]*\}', text)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict) and "papers" in parsed:
                    return parsed
            except json.JSONDecodeError:
                pass

        # Try finding any JSON object
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    # Even if "papers" key is missing, try to use it
                    return parsed
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to parse paper list JSON from text: {text[:300]}")
        return None

    @staticmethod
    def validate_paper_list(output: Dict) -> List[str]:
        """Validate a parsed paper list against required fields.

        Returns list of validation errors (empty = valid).
        """
        errors = []

        if not isinstance(output, dict):
            return ["Output is not a JSON object"]

        if "papers" not in output:
            errors.append("Missing 'papers' field")
            return errors

        papers = output["papers"]
        if not isinstance(papers, list):
            errors.append("'papers' is not an array")
            return errors

        for i, paper in enumerate(papers):
            required = ["title", "relevanceScore", "relevanceReason"]
            for field in required:
                if field not in paper or paper[field] is None:
                    errors.append(
                        f"Paper {i+1}: missing required field '{field}'"
                    )

            # Validate score range
            score = paper.get("relevanceScore")
            if score is not None:
                if not isinstance(score, (int, float)) or score < 1 or score > 10:
                    errors.append(
                        f"Paper {i+1}: relevanceScore {score} out of range 1-10"
                    )

        return errors
