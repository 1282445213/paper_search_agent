# Paper Evaluator — F1 Score, Efficiency, and Interpretability Evaluation
#
# Implements the competition scoring rubric:
# - F1 Score: 70% weight (precision + recall balance)
# - Efficiency: 20% (API calls, token count, response time)
# - Interpretability: 10% (relevance reasons, coverage analysis)
#
# Also includes paper deduplication (DOI-based, title-similarity fallback).

import logging
import re
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class PaperEvaluator:
    """Evaluates paper search results against ground truth."""

    def __init__(self):
        pass

    # ==================================================================
    # Deduplication
    # ==================================================================

    @staticmethod
    def dedup_papers(papers: List[Dict]) -> List[Dict]:
        """Multi-level paper deduplication.

        Level 1: Exact DOI match (most reliable).
        Level 2: Normalized title similarity (Jaccard > 0.85).
        Level 3: Author + year match (fuzzy, for papers without DOI).

        When merging, keeps the version with more complete metadata.
        """
        if not papers:
            return []

        deduped: Dict[str, Dict] = {}
        seen_dois: Set[str] = set()
        seen_titles: List[Tuple[Set[str], str]] = []  # [(title_tokens, key)]

        for paper in papers:
            key = PaperEvaluator._dedup_key(paper)
            if key is None:
                continue

            # Level 1: DOI match
            doi = PaperEvaluator._extract_doi(paper)
            if doi:
                doi_norm = doi.lower().strip()
                if doi_norm in seen_dois:
                    # Merge with existing
                    if key in deduped:
                        PaperEvaluator._merge_paper(deduped[key], paper)
                    continue
                seen_dois.add(doi_norm)

            # Level 2: Title similarity check
            title = paper.get("title", "").lower().strip()
            if title:
                title_tokens = set(
                    re.findall(r"[a-z0-9]+", title)
                )
                if len(title_tokens) >= 5:
                    is_dup = False
                    for prev_tokens, prev_key in seen_titles:
                        if len(title_tokens) > 0 and len(prev_tokens) > 0:
                            intersection = title_tokens & prev_tokens
                            union = title_tokens | prev_tokens
                            jaccard = len(intersection) / len(union)
                            if jaccard > 0.85:
                                # Merge with existing
                                if prev_key in deduped:
                                    PaperEvaluator._merge_paper(deduped[prev_key], paper)
                                is_dup = True
                                break
                    if is_dup:
                        continue
                    seen_titles.append((title_tokens, key))

            # Keep this paper
            if key in deduped:
                PaperEvaluator._merge_paper(deduped[key], paper)
            else:
                deduped[key] = dict(paper)

        return list(deduped.values())

    @staticmethod
    def _dedup_key(paper: Dict) -> str:
        """Generate a stable key for deduplication."""
        doi = PaperEvaluator._extract_doi(paper)
        if doi:
            return f"doi:{doi.lower()}"

        paper_id = paper.get("paperId") or paper.get("workId")
        if paper_id:
            return f"pid:{paper_id}"

        title = paper.get("title", "unknown")
        return f"title:{title.lower()[:80]}"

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
    def _merge_paper(existing: Dict, new: Dict) -> None:
        """Merge new paper data into existing, keeping more complete fields."""
        # Prefer non-empty abstract
        if not existing.get("abstract") and new.get("abstract"):
            existing["abstract"] = new["abstract"]
        # Prefer non-empty DOI
        if not PaperEvaluator._extract_doi(existing) and PaperEvaluator._extract_doi(new):
            existing["doi"] = PaperEvaluator._extract_doi(new)
        # Prefer higher citation count
        if new.get("citationCount", 0) > existing.get("citationCount", 0):
            existing["citationCount"] = new["citationCount"]
        # Keep the more complete venue
        if not existing.get("venue") and new.get("venue"):
            existing["venue"] = new["venue"]

    # ==================================================================
    # F1 Score Computation
    # ==================================================================

    def compute_f1(
        self,
        predicted_dois: List[str],
        ground_truth_dois: List[str],
    ) -> Dict[str, Any]:
        """Compute precision, recall, and F1 score.

        Args:
            predicted_dois: List of DOI/paperId from agent output.
            ground_truth_dois: List of DOI/paperId from gold standard.

        Returns:
            Dict with precision, recall, f1, TP, FP, FN counts and lists.
        """
        pred_set = self._normalize_id_set(predicted_dois)
        gt_set = self._normalize_id_set(ground_truth_dois)

        true_positives = pred_set & gt_set
        false_positives = pred_set - gt_set
        false_negatives = gt_set - pred_set

        tp = len(true_positives)
        fp = len(false_positives)
        fn = len(false_negatives)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "truePositives": tp,
            "falsePositives": fp,
            "falseNegatives": fn,
            "tpList": list(true_positives),
            "fpList": list(false_positives),
            "fnList": list(false_negatives),
            "predictedCount": len(pred_set),
            "groundTruthCount": len(gt_set),
        }

    @staticmethod
    def _normalize_id_set(ids: List[str]) -> Set[str]:
        """Normalize a list of DOIs/paperIds into a comparable set.

        Handles DOI format variations:
        - "10.xxx/xxx" == "https://doi.org/10.xxx/xxx"
        """
        normalized = set()
        for raw_id in ids:
            if not raw_id:
                continue
            # Strip whitespace and lowercase
            nid = raw_id.strip().lower()
            # Remove URL prefix
            nid = nid.replace("https://doi.org/", "")
            nid = nid.replace("http://doi.org/", "")
            nid = nid.replace("https://dx.doi.org/", "")
            if nid:
                normalized.add(nid)
        return normalized

    # ==================================================================
    # Efficiency Scoring (20% weight)
    # ==================================================================

    @staticmethod
    def compute_efficiency_score(
        api_calls: int,
        total_tokens: int,
        duration_seconds: float,
    ) -> Dict[str, Any]:
        """Compute efficiency score based on resource usage.

        Lower is better. Score is normalized relative to competition baselines.
        Expected range: 0-20 points (scaled from 0-1 in this method).

        Reference baselines (approximate):
        - Excellent: < 15 API calls, < 20000 tokens, < 60s
        - Good: < 25 API calls, < 40000 tokens, < 120s
        - Acceptable: < 40 API calls, < 80000 tokens, < 300s
        """
        # API call score (lower is better)
        if api_calls <= 15:
            api_score = 1.0
        elif api_calls <= 25:
            api_score = 0.7
        elif api_calls <= 40:
            api_score = 0.4
        else:
            api_score = 0.1

        # Token score (lower is better)
        if total_tokens <= 20000:
            token_score = 1.0
        elif total_tokens <= 40000:
            token_score = 0.7
        elif total_tokens <= 80000:
            token_score = 0.4
        else:
            token_score = 0.1

        # Time score (lower is better)
        if duration_seconds <= 60:
            time_score = 1.0
        elif duration_seconds <= 120:
            time_score = 0.7
        elif duration_seconds <= 300:
            time_score = 0.4
        else:
            time_score = 0.1

        overall = api_score * 0.4 + token_score * 0.3 + time_score * 0.3

        return {
            "apiCalls": api_calls,
            "totalTokens": total_tokens,
            "durationSeconds": round(duration_seconds, 1),
            "apiScore": round(api_score, 2),
            "tokenScore": round(token_score, 2),
            "timeScore": round(time_score, 2),
            "efficiencyScore": round(overall, 3),
        }

    # ==================================================================
    # Interpretability Scoring (10% weight)
    # ==================================================================

    @staticmethod
    def compute_interpretability_score(paper_output: Dict) -> Dict[str, Any]:
        """Score the interpretability/explainability of results.

        Checks:
        - Every paper has a relevanceReason (required).
        - Coverage analysis is present and informative.
        - Results are well-structured.
        """
        papers = paper_output.get("papers", [])

        # Check relevance reasons
        papers_with_reason = sum(
            1 for p in papers
            if p.get("relevanceReason") and len(p.get("relevanceReason", "")) > 10
        )
        reason_coverage = (
            papers_with_reason / len(papers) if papers else 0.0
        )

        # Check matched aspects
        papers_with_aspects = sum(
            1 for p in papers if p.get("matchedAspects")
        )
        aspect_coverage = (
            papers_with_aspects / len(papers) if papers else 0.0
        )

        # Check coverage analysis
        coverage = paper_output.get("coverageAnalysis", {})
        has_coverage = len(coverage) > 0
        coverage_informative = any(
            v.get("paperCount", 0) > 0 for v in coverage.values()
        ) if coverage else False

        # Check structure
        has_query = bool(paper_output.get("query"))
        has_metadata = bool(paper_output.get("searchMetadata"))

        structure_score = (
            (1.0 if has_query else 0.0)
            + (1.0 if has_coverage else 0.0)
            + (1.0 if has_metadata else 0.0)
            + (1.0 if reason_coverage > 0.8 else 0.0)
            + (1.0 if aspect_coverage > 0.5 else 0.0)
        ) / 5.0

        overall = (
            reason_coverage * 0.4
            + (1.0 if coverage_informative else 0.0) * 0.3
            + structure_score * 0.3
        )

        return {
            "papersWithReason": papers_with_reason,
            "totalPapers": len(papers),
            "reasonCoverage": round(reason_coverage, 2),
            "aspectCoverage": round(aspect_coverage, 2),
            "hasCoverageAnalysis": has_coverage,
            "coverageDimensions": len(coverage),
            "interpretabilityScore": round(overall, 3),
        }

    # ==================================================================
    # Combined Scoring
    # ==================================================================

    def compute_total_score(
        self,
        f1_result: Dict,
        efficiency_result: Dict,
        interpretability_result: Dict,
    ) -> Dict[str, Any]:
        """Compute total weighted score per competition rubric.

        Weights: F1=70%, Efficiency=20%, Interpretability=10%
        """
        f1_weighted = f1_result["f1"] * 0.70
        efficiency_weighted = efficiency_result["efficiencyScore"] * 0.20
        interpretability_weighted = (
            interpretability_result["interpretabilityScore"] * 0.10
        )

        total = f1_weighted + efficiency_weighted + interpretability_weighted

        return {
            "f1Score": f1_result["f1"],
            "f1Weighted": round(f1_weighted, 4),
            "efficiencyScore": efficiency_result["efficiencyScore"],
            "efficiencyWeighted": round(efficiency_weighted, 4),
            "interpretabilityScore": interpretability_result["interpretabilityScore"],
            "interpretabilityWeighted": round(interpretability_weighted, 4),
            "totalScore": round(total, 4),
        }
