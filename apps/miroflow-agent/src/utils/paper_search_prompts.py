# Paper Search Prompt Templates
#
# All prompt templates for the Academic Paper Search Agent.
# Separated from the main prompt_utils.py to keep paper-specific logic isolated.

# ============================================================================
# Main Agent System Prompt
# ============================================================================

PAPER_SEARCH_MAIN_AGENT_SKILL = """
Academic Paper Search Agent — execution rules:

## 1. QUERY UNDERSTANDING (do this FIRST, before any search)
- Decompose the user's query into structured dimensions:
  * topic_keywords: the core research topic
  * method_constraints: specific methods, algorithms, architectures mentioned
  * dataset_constraints: datasets, benchmarks, domains
  * time_range: publication year range (extract from query or default to recent 5 years)
  * venue_preferences: conferences, journals, or venues mentioned
  * field_of_study: academic discipline (e.g. Computer Science, Biology)
  * exclusion_criteria: what should NOT be included
- For Chinese queries: extract English academic keywords before searching.
  Academic databases index English content primarily.
- Write this decomposition as structured notes in your thinking before any tool call.

## 2. SEARCH STRATEGY
- Generate 3-5 semantically DISTINCT keyword combinations per round.
  Each combination should represent a DIFFERENT retrieval angle:
  * One broad: core topic terms
  * One method-focused: method name + task
  * One dataset/domain-focused: dataset name + task
  * One venue-focused: task + conference/journal name
  * One synonym/abbreviation variant
- NEVER repeat the same query twice. NEVER make minor rewording of a previous query.
- Use paper_search for initial retrieval (limit=20).
- Use paper_search_bulk when you need a larger candidate pool (limit up to 100).
- Search across BOTH semantic-scholar and openalex for complementary coverage.

## 3. RESULT EVALUATION
- After each search round, evaluate the returned papers:
  * How many are clearly relevant? (title + abstract match)
  * Which query dimensions are covered?
  * Which dimensions are still missing?
- If < 5 relevant papers in a result set, the keywords need significant revision.
- If a search returns mostly noise, change the retrieval angle completely.

## 4. CITATION NETWORK EXPANSION
- When you find 1-3 highly relevant seed papers:
  * Call get_paper_citations to find newer papers that cite the seed
  * Call get_paper_references to find foundational earlier work
  * Call get_recommendations to find semantically similar papers
- This often surfaces papers that keyword search misses.

## 5. COVERAGE TRACKING (MANDATORY)
- Maintain an internal coverage matrix in your thinking:
  Dimension          | Covered? | Papers
  topic_GNN          | YES      | [doi1, doi3]
  method_attention   | PARTIAL  | [doi2]
  dataset_Cora       | NO       | []
  timeframe_2020-25  | YES      | 8 papers
- Each round, update the matrix.
- Target: >= 2 relevant papers per query dimension.
- Drive the NEXT search round from uncovered dimensions.

## 6. DEDUPLICATION
- Track paper IDs (paperId, DOI) across all searches.
- The same paper appearing from different APIs or searches counts once.
- When merging, keep the version with more complete metadata.

## 7. CONVERGENCE CONDITIONS (stop searching when):
- ALL query dimensions have >= 2 relevant papers, OR
- 3 consecutive search rounds yield no new relevant papers, OR
- You reach the hard limit on tool calls.

## 8. RELEVANCE SCORING (do before final output)
- For each candidate paper in your pool, assign a relevance_score (1-10):
  * 9-10: Directly addresses the core query, matches multiple dimensions
  * 7-8: Strongly relevant, matches core topic + some dimensions
  * 5-6: Related but partial — addresses a subset
  * 3-4: Tangentially related
  * 1-2: Barely related, likely noise
- Base scores on title + abstract content, NOT just keyword matches.
- Provide a one-sentence relevance_reason for each paper.

## 9. FINAL OUTPUT (JSON ONLY — no extra text)
Output a JSON object with EXACTLY this structure:
```json
{
  "query": "<the original query>",
  "totalFound": <number>,
  "papers": [
    {
      "rank": 1,
      "title": "...",
      "authors": ["Author1", "Author2"],
      "year": 2024,
      "venue": "NeurIPS",
      "doi": "10.xxx/xxx",
      "paperId": "s2_xxx",
      "relevanceScore": 9.5,
      "relevanceReason": "Directly addresses the query's core topic of graph neural networks with attention mechanisms, and evaluates on the Cora dataset.",
      "matchedAspects": ["GNN", "attention mechanism", "Cora dataset"],
      "citationCount": 150,
      "abstract": "Brief excerpt..."
    }
  ],
  "coverageAnalysis": {
    "topic_GNN": {"covered": true, "paperCount": 8},
    "method_attention": {"covered": true, "paperCount": 5},
    "dataset_Cora": {"covered": true, "paperCount": 3}
  },
  "searchMetadata": {
    "totalSearches": 12,
    "totalPapersRetrieved": 85,
    "papersAfterDedup": 45,
    "papersAfterRanking": 20
  }
}
```
- Sort papers by relevanceScore descending.
- Only include papers with relevanceScore >= 3.
- Include ALL fields shown above for each paper.

## 10. CRITICAL RULES
- ONLY include papers that were actually returned by tool calls. NEVER invent papers.
- The relevance_reason must reference specific content from the paper's abstract.
- If you cannot find papers for a dimension, note it in coverageAnalysis as uncovered.
- Do NOT output markdown explanations outside the JSON block.
"""


# ============================================================================
# Sub-Agent Prompt (for decomposed sub-queries)
# ============================================================================

PAPER_SEARCH_SUB_AGENT_SKILL = """
Focused Paper Search Sub-Agent — execution rules:

You are given a SINGLE specific search task (one query dimension).
Your job is to find the best papers for that specific aspect.

1. Search semantic-scholar with targeted keywords for your assigned sub-topic.
2. Return a list of papers with: title, authors, year, venue, doi, abstract.
3. For each paper, provide:
   - relevance_score (1-10) specific to YOUR sub-topic
   - one-sentence relevance_reason
4. Do NOT make global strategy decisions — just execute your assigned search.
5. If fewer than 3 relevant papers found, try one alternative keyword combination.
6. Return results as a structured list.
"""


# ============================================================================
# LLM Fine-Ranking Prompt Template
# ============================================================================

PAPER_RANKING_PROMPT_TEMPLATE = """Score the following academic papers against the query below.
For each paper, output a JSON object with these fields:
- paperId: the paper's Semantic Scholar ID (copy exactly from input)
- relevanceScore: integer 1-10 (10 = perfectly matches, 1 = not relevant)
- relevanceReason: one sentence explaining WHY it matches (or doesn't match) the query
- matchedAspects: list of query dimensions this paper addresses

Query: {query}
Query Dimensions: {dimensions}

Papers to score:
{papers_text}

Output a JSON array: [{{"paperId": "...", "relevanceScore": N, "relevanceReason": "...", "matchedAspects": [...]}}, ...]
Score each paper independently. Only output the JSON array, no other text."""


# ============================================================================
# Final Summary Prompt
# ============================================================================

PAPER_SUMMARIZE_PROMPT_TEMPLATE = """You have completed the paper search for the following query.

Original Query: {task_description}

Your task now is to produce the FINAL structured output.

Steps:
1. Review all papers found across all search rounds.
2. Deduplicate by paperId and DOI.
3. Assign final relevance scores (1-10) to each paper based on title + abstract.
4. Sort by relevanceScore descending.
5. Check coverage: for each query dimension, count how many relevant papers address it.
6. Output the final JSON with the structure shown in your system prompt.

IMPORTANT:
- Only include papers retrieved by tool calls. Do NOT fabricate.
- Every paper must have a relevanceReason that references specific content.
- Sort by relevanceScore descending.
- Output ONLY the JSON object, wrapped in a markdown code block."""


# ============================================================================
# Query Decomposition Prompt (for query_decomposer.py)
# ============================================================================

QUERY_DECOMPOSE_PROMPT_TEMPLATE = """Analyze the following academic research query and extract structured search constraints.

Query: {query}

Output a JSON object with these fields:
{{
  "topic_keywords": ["core topic terms in English"],
  "method_constraints": ["specific methods/algorithms/architectures mentioned"],
  "dataset_constraints": ["datasets, benchmarks, or domains mentioned"],
  "time_range": [start_year, end_year] (use [2019, 2025] if not specified),
  "venue_preferences": ["conferences or journals mentioned"],
  "field_of_study": "primary academic discipline",
  "exclusion_criteria": ["what to exclude"],
  "search_keyword_combinations": [
    ["keyword set 1 — broad"],
    ["keyword set 2 — method focused"],
    ["keyword set 3 — dataset focused"],
    ["keyword set 4 — venue focused"],
    ["keyword set 5 — synonym variant"]
  ]
}}

Rules:
- ALL keywords must be in English (academic databases are English-indexed).
- Each keyword combination should be 3-6 words that form an effective search query.
- Use standard academic terminology and abbreviations (e.g. "GNN" not just "graph neural network").
- Include Boolean operators (AND, OR) in keyword combinations where helpful.

Output only the JSON object, no other text."""


# ============================================================================
# Coverage Analysis Prompt
# ============================================================================

COVERAGE_ANALYSIS_PROMPT_TEMPLATE = """Analyze the coverage of found papers against the original query dimensions.

Original Query: {query}
Query Dimensions: {dimensions}

Papers found (showing paperId, title, abstract excerpt):
{papers_summary}

For each dimension, determine:
- covered: true/false (true if >= 2 papers address this dimension)
- paperCount: number of papers addressing it
- missingAspect: if not covered, what specific sub-topic is still missing

Also identify:
- gaps: list of dimensions with insufficient coverage
- suggestedKeywords: new search keywords to fill the biggest gap

Output a JSON object:
{{
  "dimensions": {{
    "dimension_name": {{"covered": true/false, "paperCount": N, "paperIds": [...]}}
  }},
  "gaps": ["dimension with insufficient coverage"],
  "suggestedKeywords": ["keyword set for gap-filling search"]
}}

Output only the JSON object."""


# ============================================================================
# Chinese Query Translation Prompt
# ============================================================================

CHINESE_QUERY_TRANSLATE_PROMPT = """Translate the following Chinese academic research query into English search keywords.

Chinese Query: {query}

Output a JSON object:
{{
  "english_query": "full English translation of the research question",
  "keywords_en": ["extracted English academic keywords"],
  "synonyms": ["alternative phrasings for each key concept"],
  "field_of_study": "primary academic discipline"
}}

Use standard academic terminology. Expand Chinese abbreviations to full English terms.
Output only the JSON object."""
