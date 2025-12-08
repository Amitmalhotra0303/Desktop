import time
from datetime import datetime
from typing import Dict, List

from .models import EvaluationResult


class EvaluationPipeline:
    """
    Automated evaluation system using golden datasets and LLM-as-Judge.
    """
    
    def __init__(self):
        self.golden_dataset = self._create_golden_dataset()
        self.quality_threshold = 0.85  # 85% pass rate required
    
    def _create_golden_dataset(self) -> List[Dict]:
        """
        Create golden dataset with ideal inputs and outputs.
        In production, this would be much larger (50-100+ examples).
        """
        return [
            {
                "input": {"query": "I was charged twice for my subscription"},
                "expected_output": {"category": "billing", "confidence": 0.9}
            },
            {
                "input": {"query": "The app keeps crashing on startup"},
                "expected_output": {"category": "technical", "confidence": 0.95}
            },
            {
                "input": {"query": "Do you offer enterprise pricing?"},
                "expected_output": {"category": "sales", "confidence": 0.85}
            },
            {
                "input": {"query": "What are your business hours?"},
                "expected_output": {"category": "general", "confidence": 0.8}
            },
            {
                "input": {"query": "I need a refund for last month"},
                "expected_output": {"category": "billing", "confidence": 0.9}
            }
        ]
    
    def evaluate_prompt_version(
        self, 
        prompt_text: str, 
        model_family: str
    ) -> EvaluationResult:
        """
        Run evaluation on a prompt version using the golden dataset.
        In production, this would actually call the LLM.
        """
        print(f"\n🧪 Evaluating prompt for {model_family}...")
        print(f"   Running {len(self.golden_dataset)} test cases...")
        
        detailed_results = []
        total_latency = 0
        correct_count = 0
        
        for i, test_case in enumerate(self.golden_dataset):
            # Simulate LLM call
            time.sleep(0.1)  # Simulate API latency
            
            # Simulate response (in production, actual LLM call)
            predicted_output = self._simulate_llm_response(
                prompt_text, 
                test_case["input"], 
                model_family
            )
            
            # Evaluate correctness using LLM-as-Judge
            is_correct = self._judge_response(
                predicted_output, 
                test_case["expected_output"]
            )
            
            latency = 400 + (i * 50)  # Simulated latency
            total_latency += latency
            
            if is_correct:
                correct_count += 1
            
            detailed_results.append({
                "test_case": i + 1,
                "input": test_case["input"],
                "expected": test_case["expected_output"],
                "actual": predicted_output,
                "correct": is_correct,
                "latency_ms": latency
            })
            
            print(f"   ✓ Test case {i+1}/{len(self.golden_dataset)}: {'PASS' if is_correct else 'FAIL'}")
        
        pass_rate = correct_count / len(self.golden_dataset)
        avg_latency = total_latency / len(self.golden_dataset)
        passed_threshold = pass_rate >= self.quality_threshold
        
        result = EvaluationResult(
            run_id=f"eval_{int(time.time())}",
            version_id=f"v_{model_family}",
            model_family=model_family,
            pass_rate=pass_rate,
            avg_latency=avg_latency,
            detailed_results=detailed_results,
            passed_threshold=passed_threshold,
            timestamp=datetime.now().isoformat()
        )
        
        print(f"\n📊 Evaluation Results:")
        print(f"   Pass Rate: {pass_rate:.1%}")
        print(f"   Avg Latency: {avg_latency:.0f}ms")
        print(f"   Status: {'✅ PASSED' if passed_threshold else '❌ FAILED'} (threshold: {self.quality_threshold:.0%})")
        
        return result
    
    def _simulate_llm_response(
        self, 
        prompt: str, 
        input_data: Dict, 
        model_family: str
    ) -> Dict:
        """
        Simulate LLM response. In production, this calls the actual LLM API.
        """
        query = input_data.get("query", "")
        
        # Simulate model-specific behavior
        if "crash" in query.lower() or "technical" in query.lower():
            return {"category": "technical", "confidence": 0.9}
        elif "charged" in query.lower() or "refund" in query.lower() or "subscription" in query.lower():
            return {"category": "billing", "confidence": 0.85}
        elif "pricing" in query.lower() or "enterprise" in query.lower():
            return {"category": "sales", "confidence": 0.8}
        else:
            return {"category": "general", "confidence": 0.75}
    
    def _judge_response(self, predicted: Dict, expected: Dict) -> bool:
        """
        LLM-as-Judge to evaluate if response is correct.
        In production, this would use an LLM to judge semantic similarity.
        """
        # Simple exact match for demo
        return predicted.get("category") == expected.get("category")
