import datetime
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class ModelFamily(Enum):
    """Supported LLM model families"""
    GPT4 = "gpt-4"
    GPT4O = "gpt-4o"
    CLAUDE_35_SONNET = "claude-3.5-sonnet"
    CLAUDE_35_HAIKU = "claude-3.5-haiku"
    LLAMA_3_70B = "llama-3-70b"


class PromptStatus(Enum):
    """Status of a prompt version"""
    DRAFT = "draft"
    TESTING = "testing"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"


@dataclass
class ModelProfile:
    """Characteristics of each LLM model"""
    name: str
    instruction_style: str
    prefers_xml: bool
    prefers_json_mode: bool
    verbosity: str  # concise, moderate, detailed
    example_count: int  # optimal few-shot examples
    special_tokens: List[str]


@dataclass
class PromptVersion:
    """A specific version of a prompt optimized for a model"""
    version_id: str
    prompt_id: str
    model_family: str
    prompt_text: str
    optimization_method: str
    status: str
    performance_metrics: Dict[str, float]
    created_at: str
    approved_by: Optional[str] = None


@dataclass
class Prompt:
    """Core prompt template (model-agnostic)"""
    prompt_id: str
    name: str
    use_case: str
    base_prompt: str
    input_schema: Dict[str, str]
    output_schema: Dict[str, str]
    versions: List[PromptVersion]
    created_at: str
    updated_at: str


@dataclass
class EvaluationResult:
    """Results from evaluating a prompt version"""
    run_id: str
    version_id: str
    model_family: str
    pass_rate: float
    avg_latency: float
    detailed_results: List[Dict]
    passed_threshold: bool
    timestamp: str


MODEL_PROFILES = {
    ModelFamily.GPT4O.value: ModelProfile(
        name="GPT-4o",
        instruction_style="direct",
        prefers_xml=False,
        prefers_json_mode=True,
        verbosity="moderate",
        example_count=2,
        special_tokens=[]
    ),
    ModelFamily.CLAUDE_35_SONNET.value: ModelProfile(
        name="Claude 3.5 Sonnet",
        instruction_style="conversational",
        prefers_xml=True,
        prefers_json_mode=False,
        verbosity="detailed",
        example_count=3,
        special_tokens=["<role>", "<task>", "<output_format>"]
    ),
    ModelFamily.LLAMA_3_70B.value: ModelProfile(
        name="Llama 3 70B",
        instruction_style="direct",
        prefers_xml=False,
        prefers_json_mode=False,
        verbosity="concise",
        example_count=1,
        special_tokens=["[INST]", "[/INST]"]
    )
}
