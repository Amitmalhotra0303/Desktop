from .models import MODEL_PROFILES, ModelFamily


class PromptTranslator:
    """
    Translates prompts from one model to another using meta-prompting.
    In production, this would call a real LLM API.
    """
    
    @staticmethod
    def get_model_characteristics(model_family: str) -> str:
        """Get detailed characteristics for meta-prompt"""
        profile = MODEL_PROFILES.get(model_family)
        if not profile:
            return "Unknown model"
        
        return f"""
Model: {profile.name}
Instruction Style: {profile.instruction_style}
Prefers XML Tags: {profile.prefers_xml}
Prefers JSON Mode: {profile.prefers_json_mode}
Optimal Verbosity: {profile.verbosity}
Optimal Few-Shot Examples: {profile.example_count}
Special Tokens: {', '.join(profile.special_tokens) if profile.special_tokens else 'None'}
"""
    
    def translate_prompt(
        self, 
        original_prompt: str, 
        source_model: str, 
        target_model: str
    ) -> str:
        """
        Translate a prompt from source model to target model.
        In production, this would call GPT-4o or Claude for translation.
        """
        print(f"\n🔄 Translating prompt: {source_model} → {target_model}")
        
        # Simulate the meta-prompt that would be sent to the translator LLM
        meta_prompt = f"""You are an expert prompt engineer specializing in cross-model optimization.

TASK: Translate this prompt from {source_model} to {target_model}.

ORIGINAL PROMPT (optimized for {source_model}):
{original_prompt}

TARGET MODEL CHARACTERISTICS:
{self.get_model_characteristics(target_model)}

TRANSLATION REQUIREMENTS:
1. Preserve the core instruction logic
2. Adapt formatting to target model's preferences
3. Adjust verbosity based on target model's instruction-following style
4. Modify structure based on XML/JSON preferences
5. Update output format specifications to target model's syntax

CONSTRAINTS:
- Do not change the fundamental task or business logic
- Maintain all safety guardrails
- Ensure output schema compatibility

Return ONLY the translated prompt, no explanation.
"""
        
        # Simulate translation (in production, this calls the LLM)
        translated = self._simulate_translation(original_prompt, target_model)
        
        print(f"✅ Translation complete for {target_model}")
        return translated
    
    def _simulate_translation(self, original: str, target_model: str) -> str:
        """
        Simulate LLM translation. In production, this would be replaced with
        actual LLM API calls.
        """
        profile = MODEL_PROFILES.get(target_model)
        
        if target_model == ModelFamily.CLAUDE_35_SONNET.value:
            # Claude prefers XML structure
            return """<role>You are an expert customer support assistant specializing in query classification.</role>

<task>
Analyze the customer query and classify it into exactly one of these categories:
- billing
- technical
- sales
- general
</task>

<output_format>
Return your response as valid JSON with these fields:
- category: one of the four categories above (string)
- confidence: your confidence level from 0.0 to 1.0 (number)
</output_format>

<examples>
Query: "I can't log into my account"
Response: {"category": "technical", "confidence": 0.95}

Query: "What's the pricing for enterprise plan?"
Response: {"category": "billing", "confidence": 0.9}
</examples>

<query>
{{query}}
</query>"""
        
        elif target_model == ModelFamily.LLAMA_3_70B.value:
            # Llama prefers concise, direct instructions
            return """[INST] You are a customer support classifier.

Task: Classify queries into: billing, technical, sales, general

Output: JSON with category and confidence (0-1)

Query: {{query}} [/INST]"""
        
        else:
            # Default translation (minimal changes)
            return original
