from datetime import datetime
from typing import Dict, List, Optional

from .models import ModelFamily, Prompt, PromptStatus, PromptVersion


class PromptRegistry:
    """
    Central repository for all prompts and their versions.
    In production, this would be backed by a real database.
    """
    
    def __init__(self):
        self.prompts: Dict[str, Prompt] = {}
        self._initialize_sample_data()
    
    def _initialize_sample_data(self):
        """Initialize with sample prompts for demo"""
        sample_prompt = Prompt(
            prompt_id="prompt_001",
            name="Customer Query Classification",
            use_case="customer_support",
            base_prompt="""You are a customer support assistant. Classify the following query into one of these categories: billing, technical, sales, or general.

Provide your answer in JSON format with "category" and "confidence" fields.

Query: {{query}}""",
            input_schema={"query": "string"},
            output_schema={"category": "string", "confidence": "number"},
            versions=[
                PromptVersion(
                    version_id="v1_gpt4o",
                    prompt_id="prompt_001",
                    model_family=ModelFamily.GPT4O.value,
                    prompt_text="""You are a customer support assistant. Classify the following query into one of these categories: billing, technical, sales, or general.

Provide your answer in JSON format with "category" and "confidence" fields.

Query: {{query}}""",
                    optimization_method="manual",
                    status=PromptStatus.PRODUCTION.value,
                    performance_metrics={"accuracy": 0.92, "latency": 450, "cost": 0.008},
                    created_at=datetime.now().isoformat(),
                    approved_by="system"
                )
            ],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
        self.prompts[sample_prompt.prompt_id] = sample_prompt
    
    def get_prompt(self, prompt_id: str) -> Optional[Prompt]:
        """Retrieve a prompt by ID"""
        return self.prompts.get(prompt_id)
    
    def get_version(self, prompt_id: str, model_family: str) -> Optional[PromptVersion]:
        """Get specific version for a model"""
        prompt = self.get_prompt(prompt_id)
        if not prompt:
            return None
        
        for version in prompt.versions:
            if version.model_family == model_family:
                return version
        return None
    
    def add_version(self, prompt_id: str, version: PromptVersion):
        """Add a new version to a prompt"""
        prompt = self.get_prompt(prompt_id)
        if prompt:
            prompt.versions.append(version)
            prompt.updated_at = datetime.now().isoformat()
    
    def list_prompts(self) -> List[Prompt]:
        """List all prompts"""
        return list(self.prompts.values())
