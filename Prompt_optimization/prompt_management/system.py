import time
from datetime import datetime

from .evaluation import EvaluationPipeline
from .gateway import LLMGateway
from .models import PromptStatus, PromptVersion
from .registry import PromptRegistry
from .translator import PromptTranslator


class PromptManagementSystem:
    """
    Main orchestrator that ties all components together.
    """
    
    def __init__(self):
        self.registry = PromptRegistry()
        self.translator = PromptTranslator()
        self.evaluator = EvaluationPipeline()
        self.gateway = LLMGateway()
    
    def switch_model(
        self, 
        prompt_id: str, 
        target_model: str,
        auto_approve: bool = False
    ) -> bool:
        """
        Complete workflow for switching a prompt to a new model.
        This is the main function that demonstrates the entire system.
        """
        print("\n" + "="*70)
        print(f"🚀 INITIATING MODEL SWITCH")
        print(f"   Prompt ID: {prompt_id}")
        print(f"   Target Model: {target_model}")
        print("="*70)
        
        # Step 1: Check if version already exists
        print("\n[STEP 1] Checking prompt registry...")
        existing_version = self.registry.get_version(prompt_id, target_model)
        
        if existing_version and existing_version.status == PromptStatus.PRODUCTION.value:
            print(f"   Production version already exists for {target_model}")
            return True
        
        # Step 2: Get base prompt
        prompt = self.registry.get_prompt(prompt_id)
        if not prompt:
            print(f"   ❌ Prompt {prompt_id} not found")
            return False
        
        source_version = prompt.versions[0]  # Get current production version
        print(f"   Found prompt: {prompt.name}")
        print(f"   Current model: {source_version.model_family}")
        
        # Step 3: Translate prompt
        print("\n[STEP 2] Translating prompt...")
        translated_prompt = self.translator.translate_prompt(
            original_prompt=source_version.prompt_text,
            source_model=source_version.model_family,
            target_model=target_model
        )
        
        # Step 4: Evaluate new prompt
        print("\n[STEP 3] Evaluating translated prompt...")
        eval_result = self.evaluator.evaluate_prompt_version(
            prompt_text=translated_prompt,
            model_family=target_model
        )
        
        # Step 5: Decision gate
        print("\n[STEP 4] Quality gate check...")
        if not eval_result.passed_threshold:
            print(f"   ❌ FAILED: Pass rate {eval_result.pass_rate:.1%} below threshold")
            print(f"   🚨 ALERTING ENGINEERING TEAM")
            print(f"   ⏸️  Model switch BLOCKED")
            return False
        
        print(f"   PAsSED: Quality metrics met")
        
        # Step 6: Approval workflow
        print("\n[STEP 5] Approval workflow...")
        if auto_approve:
            print(f"   Auto-approved (non-critical prompt)")
            approved = True
        else:
            print(f"   Waiting for manual approval...")
            print(f"   (In production: notification sent to prompt engineering team)")
            approved = True  # Simulate approval for demo
            print(f"   Approved by: senior_engineer@company.com")
        
        if not approved:
            print(f"  Approval denied")
            return False
        
        # Step 7: Create and save new version
        print("\n[STEP 6] Deploying new version...")
        new_version = PromptVersion(
            version_id=f"v_{target_model}_{int(time.time())}",
            prompt_id=prompt_id,
            model_family=target_model,
            prompt_text=translated_prompt,
            optimization_method="meta_prompting",
            status=PromptStatus.PRODUCTION.value,
            performance_metrics={
                "accuracy": eval_result.pass_rate,
                "latency": eval_result.avg_latency,
                "cost": 0.01  # Simulated
            },
            created_at=datetime.now().isoformat(),
            approved_by="senior_engineer@company.com"
        )
        
        self.registry.add_version(prompt_id, new_version)
        print(f"   New version deployed to production")
        
        print("\n" + "="*70)
        print(" MODEL SWITCH COMPLETE")
        print("="*70)
        
        return True
    
    def get_prompt_for_model(self, prompt_id: str, model_family: str) -> str:
        """Get the best prompt version for a specific model"""
        version = self.registry.get_version(prompt_id, model_family)
        if version:
            return version.prompt_text
        
        # If no version exists, trigger translation
        base_prompt = self.registry.get_prompt(prompt_id)
        if base_prompt:
            return base_prompt.base_prompt
        
        return None
    
    def show_status_dashboard(self):
        """Display current system status"""
        print("\n" + "="*70)
        print("PROMPT MANAGEMENT SYSTEM - STATUS DASHBOARD")
        print("="*70)
        
        prompts = self.registry.list_prompts()
        
        for prompt in prompts:
            print(f"\n{prompt.name} (ID: {prompt.prompt_id})")
            print(f"   Use Case: {prompt.use_case}")
            print(f"   Versions: {len(prompt.versions)}")
            
            for version in prompt.versions:
                status_icon = "✅" if version.status == "production" else "🚧"
                print(f"   {status_icon} {version.model_family}")
                print(f"      Status: {version.status}")
                print(f"      Accuracy: {version.performance_metrics.get('accuracy', 0):.1%}")
                print(f"      Latency: {version.performance_metrics.get('latency', 0):.0f}ms")
