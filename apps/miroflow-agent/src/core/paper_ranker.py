# Paper Ranker — Two-Stage Academic Paper Ranking
#
# Stage 1 (Coarse): Algorithmic scoring using API metadata.
#   - No LLM calls, fast, filters from hundreds to 30-40 candidates.
# Stage 2 (Fine): LLM-based batch scoring of title+abstract.
#   - Batches of 5-10 papers per LLM call for efficiency.
#
# Inspired by PaSa Selector Agent and SPAR ranking approach.

import logging
import math
import re
from typing import Any, Dict, List, Optional

from .query_decomposer import QueryConstraints
from ..utils.paper_search_prompts import PAPER_RANKING_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)

# Venue prestige weights (top-tier conferences/journals get a boost)
VENUE_PRESTIGE = {
    # AI/ML
    "neurips": 1.0, "nips": 1.0, "icml": 0.95, "iclr": 0.95,
    "aaai": 0.85, "ijcai": 0.85, "cvpr": 0.95, "iccv": 0.9,
    "eccv": 0.85, "acl": 0.9, "emnlp": 0.85, "naacl": 0.8,
    # Systems/Architecture
    "osdi": 0.95, "sosp": 0.95, "eurosys": 0.85, "asplos": 0.9,
    "isca": 0.9, "micro": 0.85, "hpca": 0.8,
    # Databases
    "sigmod": 0.9, "vldb": 0.9, "icde": 0.8,
    # Theory
    "stoc": 0.95, "focs": 0.95, "soda": 0.85,
    # General science
    "nature": 1.0, "science": 1.0, "pnas": 0.85,
    # arXiv preprint (lowest)
    "arxiv": 0.3,
}

DEFAULT_VENUE_PRESTIGE = 0.5


class PaperRanker:
    """Two-stage paper ranking: coarse (algorithmic) → fine (LLM)."""

    def __init__(
        self,
        coarse_top_n: int = 40,
        fine_batch_size: int = 8,
    ):
        self.coarse_top_n = coarse_top_n
        self.fine_batch_size = fine_batch_size

    # ==================================================================
    # Stage 1: Coarse Ranking
    # ==================================================================

    def coarse_rank(
        self,
        papers: List[Dict],
        constraints: Optional[QueryConstraints] = None,
    ) -> List[Dict]:
        """Fast algorithmic ranking using API metadata. No LLM calls.

        Scoring formula:
            score = log(citations+1) * 0.25
                  + year_recency * 0.20
                  + venue_prestige * 0.15
                  + keyword_match * 0.40

        Returns top coarse_top_n papers sorted by coarseScore descending.
        """
        if not papers:
            return []

        current_year = 2025

        for paper in papers:
            citations = paper.get("citationCount", 0) or 0
            year = paper.get("year") or 0
            venue = paper.get("venue", "") or ""
            title = paper.get("title", "") or ""

            # Citation score (log-normalized, caps at ~1000 citations)
            citation_score = math.log(citations + 1) / math.log(1001)
            citation_score = min(citation_score, 1.0)

            # Recency score (papers within last 5 years get higher weight)
            if year > 0:
                age = max(current_year - year, 0)
                recency_score = max(0.0, 1.0 - age / 10.0)
            else:
                recency_score = 0.3

            # Venue prestige
            venue_score = self._venue_prestige(venue)

            # Keyword match score
            keyword_score = 0.3  # Default
            if constraints:
                keyword_score = self._keyword_match_score(
                    title, constraints
                )

            # Weighted sum
            coarse_score = (
                citation_score * 0.25
                + recency_score * 0.20
                + venue_score * 0.15
                + keyword_score * 0.40
            )

            paper["coarseScore"] = round(coarse_score, 3)

        # Sort and take top N
        sorted_papers = sorted(
            papers,
            key=lambda p: p.get("coarseScore", 0),
            reverse=True,
        )

        return sorted_papers[: self.coarse_top_n]

    @staticmethod
    def _venue_prestige(venue: str) -> float:
        """Look up venue prestige score. Case-insensitive partial match."""
        if not venue:
            return DEFAULT_VENUE_PRESTIGE

        venue_lower = venue.lower().strip()

        # Direct match
        if venue_lower in VENUE_PRESTIGE:
            return VENUE_PRESTIGE[venue_lower]

        # Partial match (e.g. "Advances in Neural Information Processing Systems"
        # should match "neurips")
        for key, score in VENUE_PRESTIGE.items():
            if key in venue_lower:
                return score

        return DEFAULT_VENUE_PRESTIGE

    @staticmethod
    def _keyword_match_score(title: str, constraints: QueryConstraints) -> float:
        """Score how well the paper title matches query keywords."""
        if not title or not constraints.topic_keywords:
            return 0.3

        title_lower = title.lower()
        all_keywords = list(constraints.topic_keywords)
        if constraints.method_constraints:
            all_keywords.extend(constraints.method_constraints)
        if constraints.dataset_constraints:
            all_keywords.extend(constraints.dataset_constraints)

        if not all_keywords:
            return 0.3

        matched = 0
        for kw in all_keywords:
            kw_lower = kw.lower().strip()
            # Check exact word match or substring match
            if kw_lower in title_lower:
                matched += 1
            else:
                # Check individual words for multi-word keywords
                kw_parts = kw_lower.split()
                if len(kw_parts) > 1:
                    part_matches = sum(
                        1 for p in kw_parts if p in title_lower
                    )
                    if part_matches >= len(kw_parts) * 0.5:
                        matched += 0.5

        match_ratio = matched / len(all_keywords)
        return min(match_ratio, 1.0)

    # ==================================================================
    # Stage 2: Fine Ranking (LLM)
    # ==================================================================

    async def fine_rank(
        self,
        papers: List[Dict],
        query: str,
        constraints: Optional[QueryConstraints] = None,
        llm_client: Any = None,
    ) -> List[Dict]:
        """LLM-based fine relevance scoring of title + abstract.

        Batches papers to minimize LLM calls. Each batch is scored
        independently against the original query.

        Args:
            papers: Papers with title and abstract fields.
            query: The original user query.
            constraints: Optional structured constraints for context.
            llm_client: LLM client with a `create_message` method.

        Returns:
            Papers sorted by relevanceScore descending, with
            relevanceReason and matchedAspects added.
        """
        if not papers or llm_client is None:
            # If no LLM client, annotate with placeholder scores
            return self._placeholder_annotate(papers)

        scored_papers = []
        batches = self._batch_papers(papers, self.fine_batch_size)

        for batch_idx, batch in enumerate(batches):
            try:
                batch_results = await self._score_batch(
                    batch, query, constraints, llm_client
                )
                scored_papers.extend(batch_results)
            except Exception as e:
                logger.warning(
                    f"Fine ranking batch {batch_idx} failed: {e}. "
                    f"Using fallback scores."
                )
                scored_papers.extend(self._placeholder_annotate(batch))

        # Sort by relevanceScore descending
        scored_papers.sort(
            key=lambda p: p.get("relevanceScore", 0), reverse=True
        )
        return scored_papers

    def _batch_papers(
        self, papers: List[Dict], batch_size: int
    ) -> List[List[Dict]]:
        """Split papers into batches for LLM scoring."""
        batches = []
        for i in range(0, len(papers), batch_size):
            batches.append(papers[i : i + batch_size])
        return batches

    async def _score_batch(
        self,
        batch: List[Dict],
        query: str,
        constraints: Optional[QueryConstraints],
        llm_client: Any,
    ) -> List[Dict]:
        """Score a single batch of papers via LLM."""
        # Build dimensions string
        if constraints:
            dimensions = ", ".join(constraints.dimensions)
        else:
            dimensions = "general relevance"

        # Build papers text for prompt
        papers_text_parts = []
        for i, paper in enumerate(batch):
            pid = paper.get("paperId", f"unknown_{i}")
            title = paper.get("title", "Unknown Title")
            abstract = paper.get("abstract", "")
            # Truncate long abstracts to save tokens
            if abstract and len(abstract) > 500:
                abstract = abstract[:500] + "..."
            year = paper.get("year", "?")
            venue = paper.get("venue", "Unknown venue")
            papers_text_parts.append(
                f"Paper {i+1} (ID: {pid}):\n"
                f"  Title: {title}\n"
                f"  Year: {year} | Venue: {venue}\n"
                f"  Abstract: {abstract}\n"
            )

        papers_text = "\n".join(papers_text_parts)

        # Build prompt
        prompt = PAPER_RANKING_PROMPT_TEMPLATE.format(
            query=query, dimensions=dimensions, papers_text=papers_text
        )

        message_history = [{"role": "user", "content": prompt}]

        # Call LLM
        response_text, _, _, _ = await llm_client.create_message(
            system_prompt=(
                "You are a research paper relevance scorer. "
                "Score each paper 1-10 against the query. "
                "Output only a valid JSON array."
            ),
            message_history=message_history,
            tool_definitions=[],
            keep_tool_result=0,
            step_id=0,
            task_log=None,
            agent_type="paper_ranker",
        )

        # Parse LLM response
        scored = self._parse_ranking_response(response_text, batch)
        return scored

    def _parse_ranking_response(
        self, response_text: Optional[str], batch: List[Dict]
    ) -> List[Dict]:
        """Parse LLM ranking response and merge with original paper data."""
        if not response_text:
            return self._placeholder_annotate(batch)

        import json

        scores = []
        try:
            # Try direct parse
            scores = json.loads(response_text)
        except json.JSONDecodeError:
            # Try extracting from markdown code block
            match = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", response_text)
            if match:
                try:
                    scores = json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass
            if not scores:
                # Try finding a JSON array anywhere
                match = re.search(r"\[[\s\S]*\]", response_text)
                if match:
                    try:
                        scores = json.loads(match.group(0))
                    except json.JSONDecodeError:
                        pass

        if not scores or not isinstance(scores, list):
            return self._placeholder_annotate(batch)

        # Build id → score mapping
        score_map = {}
        for item in scores:
            if isinstance(item, dict):
                pid = item.get("paperId", "")
                score_map[pid] = {
                    "relevanceScore": item.get("relevanceScore", 5),
                    "relevanceReason": item.get("relevanceReason", ""),
                    "matchedAspects": item.get("matchedAspects", []),
                }

        # Merge with original papers
        result = []
        for paper in batch:
            pid = paper.get("paperId", "")
            scored = {**paper}  # Copy original metadata
            if pid in score_map:
                scored.update(score_map[pid])
            else:
                scored["relevanceScore"] = 5
                scored["relevanceReason"] = ""
                scored["matchedAspects"] = []
            result.append(scored)

        return result

    @staticmethod
    def _placeholder_annotate(papers: List[Dict]) -> List[Dict]:
        """Annotate papers with placeholder scores when LLM is unavailable."""
        result = []
        for paper in papers:
            annotated = {**paper}
            # Use coarse score as fallback relevance
            coarse = paper.get("coarseScore", 0.5)
            annotated["relevanceScore"] = round(coarse * 10, 1)
            annotated["relevanceReason"] = (
                f"Scored by metadata: {paper.get('citationCount', 0)} citations, "
                f"venue: {paper.get('venue', 'unknown')}"
            )
            annotated["matchedAspects"] = []
            result.append(annotated)
        return result

    # ==================================================================
    # Full pipeline
    # ==================================================================

    async def rank(
        self,
        papers: List[Dict],
        query: str,
        constraints: Optional[QueryConstraints] = None,
        llm_client: Any = None,
        skip_coarse: bool = False,
    ) -> List[Dict]:
        """Full two-stage ranking pipeline.

        Args:
            papers: Candidate papers with metadata.
            query: Original user query.
            constraints: Optional structured constraints.
            llm_client: LLM client for fine ranking.
            skip_coarse: If True, skip coarse ranking (when papers are
                        already pre-filtered).

        Returns:
            Ranked papers sorted by relevanceScore descending.
        """
        # Dedup first
        seen = set()
        deduped = []
        for p in papers:
            key = p.get("paperId") or p.get("doi") or p.get("title", "")
            key = key.lower().strip()
            if key and key not in seen:
                seen.add(key)
                deduped.append(p)

        logger.info(f"Ranking {len(deduped)} papers (after dedup)")

        # Stage 1: Coarse
        if not skip_coarse and len(deduped) > self.coarse_top_n:
            candidates = self.coarse_rank(deduped, constraints)
            logger.info(
                f"Coarse ranking: {len(deduped)} → {len(candidates)} candidates"
            )
        else:
            candidates = deduped

        # Stage 2: Fine
        if llm_client is not None and len(candidates) > 0:
            ranked = await self.fine_rank(candidates, query, constraints, llm_client)
            logger.info(
                f"Fine ranking: scored {len(ranked)} papers via LLM"
            )
        else:
            ranked = self._placeholder_annotate(candidates)

        return ranked
