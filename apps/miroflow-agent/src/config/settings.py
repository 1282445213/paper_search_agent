# Configuration settings and MCP server parameter management.

import os
import sys

from dotenv import load_dotenv
from mcp import StdioServerParameters
from omegaconf import DictConfig

from ..utils.temperature_utils import resolve_temperature

load_dotenv()

# --- LLM APIs ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

# --- Academic Paper Search APIs ---
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SEMANTIC_SCHOLAR_BASE_URL = os.environ.get(
    "SEMANTIC_SCHOLAR_BASE_URL", "https://api.semanticscholar.org/graph/v1"
)
OPENALEX_EMAIL = os.environ.get("OPENALEX_EMAIL", "")
OPENALEX_BASE_URL = os.environ.get(
    "OPENALEX_BASE_URL", "https://api.openalex.org"
)

# --- Optional / Extended tool APIs ---
E2B_API_KEY = os.environ.get("E2B_API_KEY")
WHISPER_BASE_URL = os.environ.get("WHISPER_BASE_URL")
WHISPER_API_KEY = os.environ.get("WHISPER_API_KEY")
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL_NAME")
VISION_API_KEY = os.environ.get("VISION_API_KEY")
VISION_BASE_URL = os.environ.get("VISION_BASE_URL")
VISION_MODEL_NAME = os.environ.get("VISION_MODEL_NAME")
REASONING_API_KEY = os.environ.get("REASONING_API_KEY")
REASONING_BASE_URL = os.environ.get("REASONING_BASE_URL")
REASONING_MODEL_NAME = os.environ.get("REASONING_MODEL_NAME")
SUMMARY_LLM_API_KEY = os.environ.get("SUMMARY_LLM_API_KEY")
SUMMARY_LLM_BASE_URL = os.environ.get("SUMMARY_LLM_BASE_URL")
SUMMARY_LLM_MODEL_NAME = os.environ.get("SUMMARY_LLM_MODEL_NAME")


def create_mcp_server_parameters(cfg: DictConfig, agent_cfg: DictConfig):
    """Create MCP server configs based on agent configuration."""
    configs = []

    # --- Optional tools ---
    if agent_cfg.get("tools", None) is not None and "tool-python" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-python",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.python_mcp_server"],
                env={"E2B_API_KEY": E2B_API_KEY},
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-vqa" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-vqa",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.vision_mcp_server"],
                env={"OPENAI_API_KEY": OPENAI_API_KEY, "OPENAI_BASE_URL": OPENAI_BASE_URL},
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-vqa-os" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-vqa-os",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.vision_mcp_server_os"],
                env={
                    "VISION_API_KEY": VISION_API_KEY,
                    "VISION_BASE_URL": VISION_BASE_URL,
                    "VISION_MODEL_NAME": VISION_MODEL_NAME,
                },
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-transcribe" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-transcribe",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.audio_mcp_server"],
                env={"OPENAI_API_KEY": OPENAI_API_KEY, "OPENAI_BASE_URL": OPENAI_BASE_URL},
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-transcribe-os" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-transcribe-os",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.audio_mcp_server_os"],
                env={
                    "WHISPER_BASE_URL": WHISPER_BASE_URL,
                    "WHISPER_API_KEY": WHISPER_API_KEY,
                    "WHISPER_MODEL_NAME": WHISPER_MODEL_NAME,
                },
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-reasoning" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-reasoning",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.reasoning_mcp_server"],
                env={"ANTHROPIC_API_KEY": ANTHROPIC_API_KEY, "ANTHROPIC_BASE_URL": ANTHROPIC_BASE_URL},
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-reasoning-os" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-reasoning-os",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.reasoning_mcp_server_os"],
                env={
                    "REASONING_API_KEY": REASONING_API_KEY,
                    "REASONING_BASE_URL": REASONING_BASE_URL,
                    "REASONING_MODEL_NAME": REASONING_MODEL_NAME,
                },
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-reader" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-reader",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "markitdown_mcp"],
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-reading" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-reading",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.reading_mcp_server"],
            ),
        })

    if agent_cfg.get("tools", None) is not None and "stateless_python" in agent_cfg["tools"]:
        configs.append({
            "name": "stateless_python",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.dev_mcp_servers.stateless_python_server"],
                env={"E2B_API_KEY": E2B_API_KEY},
            ),
        })

    if agent_cfg.get("tools", None) is not None and "task_planner" in agent_cfg["tools"]:
        import uuid
        configs.append({
            "name": "task_planner",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.dev_mcp_servers.task_planner"],
                env={"TASK_ID": str(uuid.uuid4())},
            ),
        })

    # --- Academic Paper Search Tools ---
    if agent_cfg.get("tools", None) is not None and "tool-semantic-scholar" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-semantic-scholar",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.semantic_scholar_mcp_server"],
                env={
                    "SEMANTIC_SCHOLAR_API_KEY": SEMANTIC_SCHOLAR_API_KEY,
                    "SEMANTIC_SCHOLAR_BASE_URL": SEMANTIC_SCHOLAR_BASE_URL,
                },
            ),
        })

    if agent_cfg.get("tools", None) is not None and "tool-openalex" in agent_cfg["tools"]:
        configs.append({
            "name": "tool-openalex",
            "params": StdioServerParameters(
                command=sys.executable,
                args=["-m", "miroflow_tools.mcp_servers.openalex_mcp_server"],
                env={
                    "OPENALEX_EMAIL": OPENALEX_EMAIL,
                    "OPENALEX_BASE_URL": OPENALEX_BASE_URL,
                },
            ),
        })

    blacklist = set()
    for black_list_item in agent_cfg.get("tool_blacklist", []):
        blacklist.add((black_list_item[0], black_list_item[1]))
    return configs, blacklist


def expose_sub_agents_as_tools(sub_agents_cfg: DictConfig):
    """Convert sub-agent configs into tool definitions for the main agent."""
    sub_agents_server_params = []
    for sub_agent in sub_agents_cfg.keys():
        # Paper search sub-agent
        if "paper_search_sub_agent" in sub_agent:
            sub_agents_server_params.append(dict(
                name="paper_search_sub_agent",
                tools=[dict(
                    name="search_papers_for_subtopic",
                    description=(
                        "Search for papers matching a specific query sub-topic. "
                        "Args:\n\tsubtask: the sub-topic search description.\n"
                        "Returns: ranked paper list for this sub-topic."
                    ),
                    schema={
                        "type": "object",
                        "properties": {"subtask": {"title": "Subtask", "type": "string"}},
                        "required": ["subtask"],
                        "title": "search_papers_for_subtopicArguments",
                    },
                )],
            ))
    return sub_agents_server_params


def get_env_info(cfg: DictConfig) -> dict:
    """Collect config and env info for task logging."""
    return {
        "llm_provider": cfg.llm.provider,
        "llm_base_url": cfg.llm.base_url,
        "llm_model_name": cfg.llm.model_name,
        "llm_temperature": cfg.llm.temperature,
        "llm_temperature_main_agent": resolve_temperature(cfg, "main_agent"),
        "llm_temperature_final_summary": resolve_temperature(cfg, "final_summary"),
        "llm_top_p": cfg.llm.top_p,
        "llm_min_p": cfg.llm.min_p,
        "llm_top_k": cfg.llm.top_k,
        "llm_max_tokens": cfg.llm.max_tokens,
        "llm_repetition_penalty": cfg.llm.repetition_penalty,
        "llm_async_client": cfg.llm.async_client,
        "keep_tool_result": cfg.agent.keep_tool_result,
        "main_agent_max_turns": cfg.agent.main_agent.max_turns,
        **(
            {f"sub_{sub_agent}_max_turns": cfg.agent.sub_agents[sub_agent].max_turns
             for sub_agent in cfg.agent.sub_agents}
            if cfg.agent.sub_agents is not None else {}
        ),
        "has_openai_api_key": bool(OPENAI_API_KEY),
        "has_anthropic_api_key": bool(ANTHROPIC_API_KEY),
        "has_semantic_scholar_api_key": bool(SEMANTIC_SCHOLAR_API_KEY),
        "has_openalex_email": bool(OPENALEX_EMAIL),
        "has_e2b_api_key": bool(E2B_API_KEY),
        "openai_base_url": OPENAI_BASE_URL,
        "anthropic_base_url": ANTHROPIC_BASE_URL,
        "semantic_scholar_base_url": SEMANTIC_SCHOLAR_BASE_URL,
        "openalex_base_url": OPENALEX_BASE_URL,
    }
