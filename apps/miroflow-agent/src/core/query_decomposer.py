# Query Decomposer — Natural Language Query to Structured Constraints
#
# Parses natural language academic queries into multi-dimensional search
# constraints, generates diverse keyword combinations, and handles Chinese
# query translation. Follows the RefChain approach from SPAR paper.
#
# All LLM calls go through the caller-provided llm_client to stay within
# the existing token tracking and context management system.

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .paper_search_prompts import (
    QUERY_DECOMPOSE_PROMPT_TEMPLATE,
    CHINESE_QUERY_TRANSLATE_PROMPT,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class QueryConstraints:
    """Structured constraints extracted from a natural language query."""

    topic_keywords: List[str] = field(default_factory=list)
    method_constraints: List[str] = field(default_factory=list)
    dataset_constraints: List[str] = field(default_factory=list)
    time_range: Tuple[int, int] = (2019, 2025)
    venue_preferences: List[str] = field(default_factory=list)
    field_of_study: str = ""
    exclusion_criteria: List[str] = field(default_factory=list)
    search_keyword_combinations: List[List[str]] = field(default_factory=list)
    original_query: str = ""

    @property
    def dimensions(self) -> List[str]:
        """Return named dimensions for coverage tracking."""
        dims = []
        if self.topic_keywords:
            dims.append(f"topic:{','.join(self.topic_keywords[:3])}")
        if self.method_constraints:
            for m in self.method_constraints:
                dims.append(f"method:{m}")
        if self.dataset_constraints:
            for d in self.dataset_constraints:
                dims.append(f"dataset:{d}")
        if self.venue_preferences:
            dims.append(f"venue:{','.join(self.venue_preferences)}")
        return dims

    @property
    def dimension_count(self) -> int:
        return len(self.dimensions)


# =============================================================================
# Query Decomposer
# =============================================================================


class QueryDecomposer:
    """Parse natural language queries into structured academic search constraints.

    Uses LLM calls for semantic understanding (entity extraction, constraint
    identification, keyword generation). All LLM calls are stateless — the
    caller provides a fresh client per call.
    """

    @staticmethod
    def _is_chinese(text: str) -> bool:
        """Heuristic: does the query contain Chinese characters?"""
        return bool(re.search(r"[一-鿿]", text))

    async def translate_chinese_query(
        self, chinese_query: str, llm_client: Any
    ) -> Dict[str, Any]:
        """Translate a Chinese academic query into English search keywords.

        Args:
            chinese_query: The original Chinese query text.
            llm_client: An LLM client with a `create_message` method.

        Returns:
            Dict with 'english_query', 'keywords_en', 'synonyms', 'field_of_study'.
        """
        prompt = CHINESE_QUERY_TRANSLATE_PROMPT.format(query=chinese_query)
        message_history = [{"role": "user", "content": prompt}]

        try:
            response_text, _, _, _ = await llm_client.create_message(
                system_prompt="You are a research query translator. Output only valid JSON.",
                message_history=message_history,
                tool_definitions=[],
                keep_tool_result=0,
                step_id=0,
                task_log=None,
                agent_type="query_translator",
            )
            return self._parse_json_response(response_text)
        except Exception as e:
            logger.warning(f"Chinese query translation failed: {e}")
            # Fallback: return empty with original query as-is
            return {"english_query": chinese_query, "keywords_en": [], "synonyms": []}

    async def decompose(
        self, nl_query: str, llm_client: Any
    ) -> QueryConstraints:
        """Parse a natural language query into structured QueryConstraints.

        Uses LLM to extract topics, methods, datasets, time range, venues,
        and to generate diverse keyword combinations for search.

        Args:
            nl_query: The natural language query (Chinese or English).
            llm_client: An LLM client with a `create_message` method.

        Returns:
            QueryConstraints with all extracted dimensions.
        """
        # Step 1: If Chinese, translate first to get English keywords
        working_query = nl_query
        if self._is_chinese(nl_query):
            translation = await self.translate_chinese_query(nl_query, llm_client)
            if translation.get("english_query"):
                working_query = translation["english_query"]
                logger.info(f"Translated Chinese query to: {working_query}")

        # Step 2: Decompose into constraints via LLM
        prompt = QUERY_DECOMPOSE_PROMPT_TEMPLATE.format(query=working_query)
        message_history = [{"role": "user", "content": prompt}]

        try:
            response_text, _, _, _ = await llm_client.create_message(
                system_prompt=(
                    "You are a research query analyzer. Extract structured "
                    "constraints from academic queries. Output only valid JSON."
                ),
                message_history=message_history,
                tool_definitions=[],
                keep_tool_result=0,
                step_id=1,
                task_log=None,
                agent_type="query_decomposer",
            )
            result = self._parse_json_response(response_text)
        except Exception as e:
            logger.warning(f"Query decomposition failed: {e}, using basic fallback")
            result = self._basic_fallback(nl_query)

        # Step 3: Build constraints object
        constraints = QueryConstraints(
            topic_keywords=result.get("topic_keywords", []),
            method_constraints=result.get("method_constraints", []),
            dataset_constraints=result.get("dataset_constraints", []),
            time_range=tuple(result.get("time_range", [2019, 2025])),
            venue_preferences=result.get("venue_preferences", []),
            field_of_study=result.get("field_of_study", ""),
            exclusion_criteria=result.get("exclusion_criteria", []),
            search_keyword_combinations=result.get("search_keyword_combinations", []),
            original_query=nl_query,
        )

        # Step 4: If LLM didn't generate keywords, create basic ones
        if not constraints.search_keyword_combinations:
            constraints.search_keyword_combinations = (
                self._generate_fallback_keywords(constraints)
            )

        return constraints

    def _basic_fallback(self, query: str) -> Dict:
        """Minimal fallback when LLM decomposition fails — extract keywords heuristically."""
        words = query.split()
        keywords = [w.strip(".,;:!?\"'()") for w in words if len(w) > 3]
        return {
            "topic_keywords": keywords[:5],
            "method_constraints": [],
            "dataset_constraints": [],
            "time_range": [2019, 2025],
            "venue_preferences": [],
            "field_of_study": "",
            "exclusion_criteria": [],
            "search_keyword_combinations": [keywords[:5]],
        }

    def _generate_fallback_keywords(
        self, constraints: QueryConstraints
    ) -> List[List[str]]:
        """Generate basic keyword combinations from extracted constraints."""
        combinations = []

        # Broad
        broad = list(constraints.topic_keywords[:4])
        if broad:
            combinations.append(broad)

        # Method-focused
        if constraints.method_constraints:
            combinations.append(
                constraints.topic_keywords[:2] + constraints.method_constraints[:2]
            )

        # Dataset-focused
        if constraints.dataset_constraints:
            combinations.append(
                constraints.topic_keywords[:2] + constraints.dataset_constraints[:2]
            )

        # Venue-focused (if applicable)
        if constraints.venue_preferences:
            combinations.append(
                constraints.topic_keywords[:2] + [constraints.venue_preferences[0]]
            )

        return combinations

    @staticmethod
    def _parse_json_response(text: Optional[str]) -> Dict:
        """Robust JSON extraction from LLM response."""
        if not text:
            return {}

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Try finding the first { ... } block
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to parse JSON from LLM response: {text[:200]}")
        return {}
