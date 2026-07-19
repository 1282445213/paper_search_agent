# Prompt templates and utilities for agent system prompts.

from datetime import date as date_type


# ============================================================================
# Format / Error Constants
# ============================================================================

FORMAT_ERROR_MESSAGE = "No structured output found in the final answer."
BLOCKED_BY_POLICY_MESSAGE = "BLOCKED_BY_POLICY"
BLOCKED_JUDGE_TYPE = "provider_safety"

# ============================================================================
# Failure Experience Templates (for context compression retry)
# ============================================================================

FAILURE_EXPERIENCE_HEADER = """

=== Previous Attempts Analysis ===
The following summarizes what was tried before and why it didn't work. Use this to guide a NEW approach.

"""

FAILURE_EXPERIENCE_ITEM = """[Attempt {attempt_number}]
{failure_summary}

"""

FAILURE_EXPERIENCE_FOOTER = """=== End of Analysis ===

Based on the above, you should try a different strategy this time.
"""

FAILURE_SUMMARY_PROMPT = """The task was not completed successfully. Do NOT call any tools. Provide a summary:

Failure type: [incomplete / blocked / misdirected / format_missed]
  - incomplete: ran out of turns before finishing
  - blocked: got stuck due to tool failure or missing information
  - misdirected: went down the wrong path
  - format_missed: found the answer but forgot to format correctly
What happened: [describe the approach taken and why a final answer was not reached]
Useful findings: [list any facts, intermediate results, or conclusions discovered that should be reused]"""

FAILURE_SUMMARY_THINK_CONTENT = """We need to write a structured post-mortem style summary **without calling any tools**, explaining why the task was not completed, using these required sections:

* **Failure type**: pick one from **incomplete / blocked / misdirected / format_missed**
* **What happened**: describe the approach taken and why it didn't reach a final answer
* **Useful findings**: list any facts, intermediate results, or conclusions that can be reused"""

FAILURE_SUMMARY_ASSISTANT_PREFIX = (
    f"<think>\n{FAILURE_SUMMARY_THINK_CONTENT}\n</think>\n\n"
)

# ============================================================================
# MCP Parsing
# ============================================================================

mcp_tags = [
    "<use_mcp_tool>", "</use_mcp_tool>",
    "<server_name>", "</server_name>",
    "<arguments>", "</arguments>",
]

refusal_keywords = [
    "time constraint",
    "I'm sorry, but I can't",
    "I'm sorry, I cannot solve",
]


# ============================================================================
# System Prompts
# ============================================================================

def generate_mcp_system_prompt(date: date_type, mcp_servers):
    """Generate the MCP (Model Context Protocol) system prompt for LLM."""
    formatted_date = date.strftime("%Y-%m-%d")

    template = f"""In this environment you have access to a set of tools you can use to answer the user's question.

You only have access to the tools provided below. You can only use one tool per message, and will receive the result of that tool in the user's next response. You use tools step-by-step to accomplish a given task, with each tool-use informed by the result of the previous tool-use. Today is: {formatted_date}

# Tool-Use Formatting Instructions

Tool-use is formatted using XML-style tags. The tool-use is enclosed in <use_mcp_tool></use_mcp_tool> and each parameter is similarly enclosed within its own set of tags.

The Model Context Protocol (MCP) connects to servers that provide additional tools and resources to extend your capabilities. You can use the server's tools via the `use_mcp_tool`.

Description:
Request to use a tool provided by a MCP server. Each MCP server can provide multiple tools with different capabilities. Tools have defined input schemas that specify required and optional parameters.

Parameters:
- server_name: (required) The name of the MCP server providing the tool
- tool_name: (required) The name of the tool to execute
- arguments: (required) A JSON object containing the tool's input parameters, following the tool's input schema, quotes within string must be properly escaped, ensure it's valid JSON

Usage:
<use_mcp_tool>
<server_name>server name here</server_name>
<tool_name>tool name here</tool_name>
<arguments>
{{
"param1": "value1",
"param2": "value2 \\"escaped string\\""
}}
</arguments>
</use_mcp_tool>

Important Notes:
- Tool-use must be placed **at the end** of your response, **top-level**, and not nested within other tags.
- Always adhere to this format for the tool use to ensure proper parsing and execution.

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:

"""

    if mcp_servers and len(mcp_servers) > 0:
        for server in mcp_servers:
            template += f"\n## Server name: {server['name']}\n"
            if "tools" in server and len(server["tools"]) > 0:
                for tool in server["tools"]:
                    if "error" in tool and "name" not in tool:
                        continue
                    template += f"### Tool name: {tool['name']}\n"
                    template += f"Description: {tool['description']}\n"
                    template += f"Input JSON schema: {tool['schema']}\n"

    template += """
# General Objective

You accomplish a given task iteratively, breaking it down into clear steps and working through them methodically.

"""
    return template


def generate_no_mcp_system_prompt(date: date_type):
    """Generate a minimal system prompt without MCP tool definitions."""
    formatted_date = date.strftime("%Y-%m-%d")
    return (
        "In this environment you have access to a set of tools you can use to answer the user's question. "
        f"Today is: {formatted_date}\n"
        "Important Notes:\n"
        "- Tool-use must be placed **at the end** of your response, **top-level**, and not nested within other tags.\n"
        "- Always adhere to this format for the tool use to ensure proper parsing and execution.\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format.\n\n"
        "# General Objective\n\n"
        "You accomplish a given task iteratively, breaking it down into clear steps and working through them methodically.\n"
    )


# ============================================================================
# Agent-Specific Prompts
# ============================================================================

def generate_agent_specific_system_prompt(agent_type="", extra_instruction: str = ""):
    """Generate agent-specific objective prompt."""
    if agent_type == "main":
        system_prompt = """\n# Agent Specific Objective

You are a task-solving agent that uses tools step-by-step to accomplish the user's request. Your goal is to provide complete, accurate results using the available tools.

"""
    elif agent_type == "paper_search":
        system_prompt = """# Agent Specific Objective

You are an Academic Paper Search Agent. Your task is to find, evaluate, and rank research papers matching a natural language query. You search academic databases (Semantic Scholar, OpenAlex), evaluate relevance from titles and abstracts, explore citation networks, and output a structured ranked paper list.

"""
    elif agent_type == "paper_search_sub_agent":
        system_prompt = """# Agent Specific Objective

You are a focused Academic Paper Search sub-agent. You search for papers matching a specific query sub-topic. You return a ranked paper list with relevance scoring for your assigned sub-topic only.

"""
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    if extra_instruction:
        system_prompt = (
            f"{system_prompt.strip()}\n\n"
            "# Task-Specific Execution Skill\n\n"
            f"{extra_instruction.strip()}\n"
        )

    return system_prompt.strip()


def generate_agent_summarize_prompt(task_description, agent_type=""):
    """Generate the final summarization prompt for an agent."""
    if agent_type == "main":
        summarize_prompt = (
            "Summarize the above conversation and produce your final output.\n\n"
            "Do NOT call any tools. Do NOT perform any new search or external lookup.\n"
            "Use only the information already present in the conversation.\n\n"
            "The original task is repeated here for reference:\n\n"
            f'"{task_description}"\n\n'
            "Produce your final output according to the format specified in your system prompt.\n"
            "If your system prompt specifies JSON output, output only valid JSON.\n"
            "If your system prompt specifies \\boxed{}, wrap your final answer in \\boxed{}.\n"
            "Do NOT include any extra explanation or commentary outside the required format."
        )
    elif agent_type == "paper_search":
        summarize_prompt = (
            "We are now ending this session. You must NOT initiate any further tool use.\n"
            "This is your final opportunity to output the structured paper list.\n\n"
            "The original query is repeated here for reference:\n\n"
            f'"{task_description}"\n\n'
            "Instructions:\n"
            "1. Review ALL papers found across all search rounds.\n"
            "2. Deduplicate by paperId and DOI.\n"
            "3. Assign final relevance scores (1-10) to each paper.\n"
            "4. Sort by relevanceScore descending.\n"
            "5. Output the final JSON according to the structure in your system prompt.\n\n"
            "CRITICAL:\n"
            "- Only include papers actually returned by tool calls. Do NOT fabricate.\n"
            "- Every paper MUST have a relevanceReason.\n"
            "- Include coverageAnalysis.\n"
            "- Output ONLY the JSON object wrapped in ```json ... ```.\n"
            "- No explanatory text outside the JSON block."
        )
    elif agent_type == "paper_search_sub_agent":
        summarize_prompt = (
            "We are now ending this session. You must NOT initiate any further tool use.\n"
            "This is your final opportunity to report your findings.\n\n"
            "The original sub-task:\n\n"
            f'"{task_description}"\n\n'
            "Output a structured list of papers found for this sub-topic, including:\n"
            "- title, authors, year, venue, doi, abstract\n"
            "- relevance_score (1-10) specific to your sub-topic\n"
            "- one-sentence relevance_reason\n\n"
            "Only include papers you actually retrieved. Do not fabricate."
        )
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    return summarize_prompt.strip()
