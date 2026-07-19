# Search Strategy Coordinator — Iterative Paper Search Pipeline
#
# Coordinates the full iterative paper search process:
# 1. Initial broad search → collect candidate papers
# 2. Coverage gap analysis → identify uncovered query dimensions
# 3. Targeted re-search → fill gaps
# 4. Citation network expansion → follow citations from seed papers
# 5. Convergence check → stop when coverage is sufficient
#
# This module is designed to work within the existing Orchestrator's ReAct loop.
# The Orchestrator handles turn-by-turn execution; this module provides the
# strategy decisions (what to search next, when to stop).

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .query_decomposer import QueryConstraints

logger = logging.getLogger(__name__)


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class SearchState:
    """Tracks the state of an ongoing paper search across ReAct turns."""

    constraints: QueryConstraints
    candidate_papers: Dict[str, Dict] = field(default_factory=dict)
    searched_queries: Set[str] = field(default_factory=set)
    seed_paper_ids: List[str] = field(default_factory=list)
    citation_expanded_from: Set[str] = field(default_factory=set)
    turn_count: int = 0
    consecutive_no_new: int = 0
    coverage: Dict[str, Dict] = field(default_factory=dict)
    phase: str = "initial_search"  # initial_search | gap_fill | citation_expansion | done

    def record_search(self, query: str) -> None:
        """Record a search query as executed."""
        self.searched_queries.add(self._normalize_query(query))

    def is_duplicate(self, query: str) -> bool:
        """Check if a query is a near-duplicate of a previous search."""
        normalized = self._normalize_query(query)
        if normalized in self.searched_queries:
            return True
        # Check substring containment
        for prev in self.searched_queries:
            if normalized in prev or prev in normalized:
                if len(normalized) > 10 and len(prev) > 10:
                    return True
        return False

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalize a query for duplicate detection."""
        return " ".join(query.lower().split())

    def add_papers(self, papers: List[Dict]) -> int:
        """Add papers to candidate pool. Returns count of NEW papers added."""
        new_count = 0
        for paper in papers:
            key = self._paper_key(paper)
            if key and key not in self.candidate_papers:
                self.candidate_papers[key] = paper
                new_count += 1
            elif key and key in self.candidate_papers:
                # Merge: keep version with more complete metadata
                existing = self.candidate_papers[key]
                if not existing.get("abstract") and paper.get("abstract"):
                    self.candidate_papers[key] = paper
                elif not existing.get("doi") and paper.get("doi"):
                    existing["doi"] = paper["doi"]
        return new_count

    @staticmethod
    def _paper_key(paper: Dict) -> Optional[str]:
        """Generate a stable key for paper deduplication.

        Priority: DOI > paperId > normalized title.
        """
        doi = paper.get("doi") or (paper.get("externalIds") or {}).get("DOI")
        if doi:
            return f"doi:{doi.lower()}"

        paper_id = paper.get("paperId")
        if paper_id:
            return f"s2:{paper_id}"

        title = paper.get("title", "")
        if title:
            # Normalized title as fallback key
            norm = " ".join(title.lower().split())
            norm = "".join(c for c in norm if c.isalnum() or c.isspace())
            if len(norm) > 20:
                return f"title:{norm[:100]}"

        return None

    def get_uncovered_dimensions(self) -> List[str]:
        """Return query dimensions that don't yet have >= 2 papers."""
        uncovered = []
        for dim, info in self.coverage.items():
            if info.get("paperCount", 0) < 2:
                uncovered.append(dim)
        return uncovered

    @property
    def paper_count(self) -> int:
        return len(self.candidate_papers)

    @property
    def is_done(self) -> bool:
        return self.phase == "done"


# =============================================================================
# Search Strategy
# =============================================================================


class SearchStrategy:
    """Coordinates iterative paper search decisions.

    Works within the Orchestrator's ReAct loop — at each turn, the strategy
    assesses the current state and recommends the next action.

    Typical lifecycle:
        initial_search (turns 1-4)
        → gap_fill (turns 5-8)
        → citation_expansion (turns 9-12)
        → done (convergence met or budget exhausted)
    """

    def __init__(
        self,
        constraints: QueryConstraints,
        max_turns: int = 30,
        max_searches: int = 20,
        papers_per_search: int = 20,
        min_papers_per_dimension: int = 2,
        max_consecutive_no_new: int = 3,
    ):
        self.state = SearchState(constraints=constraints)
        self.max_turns = max_turns
        self.max_searches = max_searches
        self.papers_per_search = papers_per_search
        self.min_papers_per_dimension = min_papers_per_dimension
        self.max_consecutive_no_new = max_consecutive_no_new

        # Initialize coverage tracking from constraints
        for dim in constraints.dimensions:
            self.state.coverage[dim] = {
                "covered": False,
                "paperCount": 0,
                "paperIds": [],
            }

    # ------------------------------------------------------------------
    # Phase decisions
    # ------------------------------------------------------------------

    def decide_next_phase(self) -> str:
        """Determine which search phase to be in."""
        state = self.state

        # Phase 1: Initial broad search
        if state.phase == "initial_search":
            if state.consecutive_no_new >= self.max_consecutive_no_new:
                state.phase = "gap_fill"
                logger.info("Switching to gap_fill phase: no new papers from broad search")
            elif len(state.searched_queries) >= 5:
                # After 5 broad searches, check if we have enough
                if state.paper_count >= 15 or not self.state.get_uncovered_dimensions():
                    state.phase = "gap_fill"
                    logger.info("Switching to gap_fill phase: sufficient initial pool")
            return state.phase

        # Phase 2: Gap fill
        if state.phase == "gap_fill":
            uncovered = self.state.get_uncovered_dimensions()
            if not uncovered:
                state.phase = "citation_expansion"
                logger.info("Switching to citation_expansion: all dimensions covered")
            elif state.consecutive_no_new >= self.max_consecutive_no_new:
                state.phase = "citation_expansion"
                logger.info("Switching to citation_expansion: gap fill exhausted")
            return state.phase

        # Phase 3: Citation expansion
        if state.phase == "citation_expansion":
            if state.paper_count >= 30 or state.consecutive_no_new >= 2:
                state.phase = "done"
                logger.info("Search complete: sufficient papers or expansion exhausted")
            return state.phase

        return state.phase

    # ------------------------------------------------------------------
    # Next action decisions
    # ------------------------------------------------------------------

    def get_next_keywords(self) -> List[str]:
        """Generate the next set of search keywords based on current phase."""
        state = self.state
        constraints = state.constraints

        if state.phase == "initial_search":
            return self._get_initial_keywords(constraints)

        elif state.phase == "gap_fill":
            return self._get_gap_fill_keywords(constraints)

        elif state.phase == "citation_expansion":
            return []  # Citation search doesn't use keywords

        return []

    def _get_initial_keywords(self, constraints: QueryConstraints) -> List[str]:
        """Get keyword combinations for initial broad search.

        Cycles through the pre-generated combinations, skipping duplicates.
        """
        combos = constraints.search_keyword_combinations
        if not combos:
            return [" ".join(constraints.topic_keywords)]

        # Find an unused combination
        for combo in combos:
            query = " ".join(combo)
            if not self.state.is_duplicate(query):
                return [query]

        # If all used, generate a variant with year constraint
        base = constraints.topic_keywords[:3]
        year_mod = f"({constraints.time_range[0]}-{constraints.time_range[1]})"
        return [f"{' '.join(base)} recent {year_mod}"]

    def _get_gap_fill_keywords(self, constraints: QueryConstraints) -> List[str]:
        """Generate targeted keywords for uncovered dimensions."""
        uncovered = self.state.get_uncovered_dimensions()

        if not uncovered:
            return []

        keywords = []
        for dim in uncovered[:2]:  # Fill at most 2 gaps at a time
            # Parse dimension string: "method:attention mechanism" or "dataset:Cora"
            if ":" in dim:
                dim_type, dim_value = dim.split(":", 1)
                if dim_type == "dataset":
                    keywords.append(
                        f"{' '.join(constraints.topic_keywords[:2])} {dim_value.strip()}"
                    )
                elif dim_type == "method":
                    keywords.append(f"{dim_value.strip()} {' '.join(constraints.topic_keywords[:1])}")
                elif dim_type == "venue":
                    keywords.append(
                        f"{' '.join(constraints.topic_keywords[:2])} {dim_value.strip()}"
                    )
                elif dim_type == "topic":
                    keywords.append(dim_value.strip())

        # Filter duplicates
        return [k for k in keywords if not self.state.is_duplicate(k)]

    def get_next_citation_target(self) -> Optional[str]:
        """Get the next seed paper ID for citation expansion.

        Returns None if all seeds have been expanded.
        """
        for pid in self.state.seed_paper_ids:
            if pid not in self.state.citation_expanded_from:
                return pid
        return None

    def mark_citation_expanded(self, paper_id: str) -> None:
        """Mark a seed paper as having had its citations explored."""
        self.state.citation_expanded_from.add(paper_id)

    # ------------------------------------------------------------------
    # Seed paper identification
    # ------------------------------------------------------------------

    def identify_seed_papers(self, min_relevance: float = 7.0, max_seeds: int = 5) -> None:
        """Identify top papers in candidate pool as seeds for citation expansion.

        Seeds are papers with the highest citation counts that are likely
        to be well-connected in the citation graph.
        """
        papers = list(self.state.candidate_papers.values())

        # Sort by citation count (descending) — highly cited papers are better seeds
        sorted_papers = sorted(
            papers,
            key=lambda p: p.get("citationCount", 0),
            reverse=True,
        )

        seeds = []
        for p in sorted_papers:
            pid = p.get("paperId")
            if pid and pid not in self.state.citation_expanded_from:
                seeds.append(pid)
            if len(seeds) >= max_seeds:
                break

        self.state.seed_paper_ids = seeds
        logger.info(f"Identified {len(seeds)} seed papers for citation expansion")

    # ------------------------------------------------------------------
    # Coverage update
    # ------------------------------------------------------------------

    def update_coverage(self, papers: List[Dict]) -> None:
        """Update coverage tracking for a batch of scored papers.

        Each paper should have matchedAspects from LLM scoring.
        """
        for paper in papers:
            aspects = paper.get("matchedAspects", [])
            if not aspects:
                continue

            paper_id = self.state._paper_key(paper)
            for aspect in aspects:
                # Match aspect to a coverage dimension
                matched_dim = self._match_aspect_to_dimension(aspect)
                if matched_dim and matched_dim in self.state.coverage:
                    info = self.state.coverage[matched_dim]
                    if paper_id not in info.get("paperIds", []):
                        info["paperCount"] = info.get("paperCount", 0) + 1
                        info.setdefault("paperIds", []).append(paper_id)
                    info["covered"] = info["paperCount"] >= self.min_papers_per_dimension

    def _match_aspect_to_dimension(self, aspect: str) -> Optional[str]:
        """Fuzzy-match an LLM-reported aspect to a coverage dimension."""
        aspect_lower = aspect.lower().strip()

        # Direct match
        for dim in self.state.coverage:
            dim_value = dim.split(":", 1)[-1].lower().strip()
            if dim_value in aspect_lower or aspect_lower in dim_value:
                return dim

        # Substring match
        for dim in self.state.coverage:
            dim_value = dim.split(":", 1)[-1].lower().strip()
            dim_parts = set(dim_value.replace(",", " ").split())
            aspect_parts = set(aspect_lower.replace(",", " ").split())
            if dim_parts & aspect_parts:
                return dim

        return None

    # ------------------------------------------------------------------
    # Completion check
    # ------------------------------------------------------------------

    def should_stop(self) -> Tuple[bool, str]:
        """Determine if the search should stop.

        Returns:
            (should_stop, reason) — reason is empty string if not stopping.
        """
        state = self.state

        # Check all dimensions covered
        uncovered = state.get_uncovered_dimensions()
        if not uncovered and state.paper_count >= 5:
            return True, "All query dimensions covered with sufficient papers"

        # Check max turns (use searched_queries count as proxy)
        if len(state.searched_queries) >= self.max_searches:
            return True, f"Reached max searches ({self.max_searches})"

        # Check consecutive no-new
        if state.consecutive_no_new >= self.max_consecutive_no_new + 1:
            return True, f"No new papers in {self.max_consecutive_no_new} consecutive rounds"

        # Check explicit done phase
        if state.phase == "done":
            return True, "Search phase complete"

        return False, ""

    def get_summary(self) -> Dict:
        """Get a summary of the current search state for logging."""
        state = self.state
        return {
            "phase": state.phase,
            "papers_found": state.paper_count,
            "searches_executed": len(state.searched_queries),
            "dimensions_covered": sum(
                1 for d in state.coverage.values() if d.get("covered")
            ),
            "dimensions_total": len(state.coverage),
            "uncovered_dimensions": state.get_uncovered_dimensions(),
            "seed_papers": len(state.seed_paper_ids),
            "citation_expansions": len(state.citation_expanded_from),
        }
