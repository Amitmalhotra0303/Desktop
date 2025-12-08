"""
LLM-Agnostic Prompt Management System - Modularized
A production-ready framework for managing prompts across multiple LLM providers
with automatic translation, evaluation, and quality assurance.
"""

import json
import sys
from datetime import datetime

from prompt_management import (
    ModelFamily,
    Prompt,
    PromptManagementSystem,
    MODEL_PROFILES
)


def main():
    """
    Main demo function showing the complete workflow
    """
    print("\n" + "="*70)
    print(" LLM-AGNOSTIC PROMPT MANAGEMENT SYSTEM - POC")
    print("   Demonstrating automatic model switching with quality assurance")
    print("="*70)
    
    # Initialize system
    system = PromptManagementSystem()
    
    # Show initial state
    system.show_status_dashboard()
    
    # Simulate switching to Claude
    print("\n\n" + " SCENARIO: User requests switch to Claude 3.5 Sonnet for better reasoning")
    success = system.switch_model(
        prompt_id="prompt_001",
        target_model=ModelFamily.CLAUDE_35_SONNET.value,
        auto_approve=False
    )
    
    if success:
        # Show updated state
        system.show_status_dashboard()
        
        # Demonstrate usage
        print("\n\n" + "="*70)
        print(" TESTING NEW PROMPT IN PRODUCTION")
        print("="*70)
        
        prompt_text = system.get_prompt_for_model(
            "prompt_001", 
            ModelFamily.CLAUDE_35_SONNET.value
        )
        
        test_query = "My credit card was charged three times"
        response = system.gateway.call_llm(
            model_family=ModelFamily.CLAUDE_35_SONNET.value,
            prompt=prompt_text,
            input_data={"query": test_query}
        )
        
        print(f"\nTest Query: {test_query}")
        print(f"Response: {json.dumps(response, indent=2)}")
    
    print("\n\n" + "="*70)
    print("="*70)
    print("\nKey Features Demonstrated:")
    print("  Model Abstraction Layer")
    print("  Prompt Registry with Versioning")
    print("  Meta-Prompting Translation")
    print("  Automated Evaluation Pipeline")
    print("  Quality Gate Enforcement")
    print("  Approval Workflow")
    print("  Production Deployment")
    print("\nNext Steps:")
    print("  • Integrate with real LLM APIs (OpenAI, Anthropic, etc.)")
    print("  • Add PostgreSQL for persistent storage")
    print("  • Implement DSPy for advanced optimization")
    print("  • Add monitoring and alerting")
    print("  • Build UI dashboard")


# ============================================================================
# INTERACTIVE TESTING & EXPERIMENTATION
# ============================================================================

def interactive_demo():
    """
    Interactive mode for testing different scenarios
    """
    system = PromptManagementSystem()
    
    while True:
        print("\n" + "="*70)
        print(" INTERACTIVE TESTING MENU")
        print("="*70)
        print("1. Show Current Status Dashboard")
        print("2. Switch Model (with Full Workflow)")
        print("3. Test a Prompt with Custom Input")
        print("4. View Prompt Versions")
        print("5. Run Evaluation Only")
        print("6. Add New Prompt Template")
        print("7. Compare Models Side-by-Side")
        print("8. Run Full Demo")
        print("9. Exit")
        print("="*70)
        
        choice = input("\nEnter your choice (1-9): ").strip()
        
        if choice == "1":
            system.show_status_dashboard()
        
        elif choice == "2":
            print("\nAvailable Models:")
            for i, model in enumerate(ModelFamily, 1):
                print(f"{i}. {model.value}")
            
            model_choice = input("\nSelect target model (1-5): ").strip()
            models = list(ModelFamily)
            if model_choice.isdigit() and 1 <= int(model_choice) <= len(models):
                target_model = models[int(model_choice) - 1].value
                system.switch_model("prompt_001", target_model, auto_approve=False)
            else:
                print(" Invalid choice")
        
        elif choice == "3":
            print("\nAvailable Models:")
            for i, model in enumerate(ModelFamily, 1):
                print(f"{i}. {model.value}")
            
            model_choice = input("Select model (1-5): ").strip()
            models = list(ModelFamily)
            
            if model_choice.isdigit() and 1 <= int(model_choice) <= len(models):
                model = models[int(model_choice) - 1].value
                query = input("Enter your test query: ").strip()
                
                prompt_text = system.get_prompt_for_model("prompt_001", model)
                if prompt_text:
                    response = system.gateway.call_llm(
                        model_family=model,
                        prompt=prompt_text,
                        input_data={"query": query}
                    )
                    print(f"\n Response: {json.dumps(response, indent=2)}")
                else:
                    print(" No prompt available for this model")
            else:
                print(" Invalid choice")
        
        elif choice == "4":
            prompt = system.registry.get_prompt("prompt_001")
            if prompt:
                print(f"\n {prompt.name}")
                print(f"Base Prompt:\n{prompt.base_prompt}\n")
                print("Versions:")
                for v in prompt.versions:
                    print(f"\n  Model: {v.model_family}")
                    print(f"  Status: {v.status}")
                    print(f"  Prompt:\n{v.prompt_text[:200]}...")
        
        elif choice == "5":
            print("\nAvailable Models:")
            for i, model in enumerate(ModelFamily, 1):
                print(f"{i}. {model.value}")
            
            model_choice = input("Select model to evaluate (1-5): ").strip()
            models = list(ModelFamily)
            
            if model_choice.isdigit() and 1 <= int(model_choice) <= len(models):
                model = models[int(model_choice) - 1].value
                prompt_text = system.get_prompt_for_model("prompt_001", model)
                
                if prompt_text:
                    result = system.evaluator.evaluate_prompt_version(prompt_text, model)
                    print(f"\n Detailed Results:")
                    for test in result.detailed_results:
                        print(f"\n  Test {test['test_case']}: {'PASS' if test['correct'] else 'FAIL'}")
                        print(f"    Input: {test['input']}")
                        print(f"    Expected: {test['expected']}")
                        print(f"    Actual: {test['actual']}")
                else:
                    print(" No prompt available for this model")
            else:
                print(" Invalid choice")
        
        elif choice == "6":
            print("\n📝 Add New Prompt Template")
            name = input("Prompt name: ").strip()
            use_case = input("Use case: ").strip()
            base_prompt = input("Base prompt text: ").strip()
            
            new_prompt = Prompt(
                prompt_id=f"prompt_{len(system.registry.prompts) + 1:03d}",
                name=name,
                use_case=use_case,
                base_prompt=base_prompt,
                input_schema={"input": "string"},
                output_schema={"output": "string"},
                versions=[],
                created_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat()
            )
            system.registry.prompts[new_prompt.prompt_id] = new_prompt
            print(f" Added prompt: {new_prompt.prompt_id}")
        
        elif choice == "7":
            query = input("\nEnter test query: ").strip()
            print("\n" + "="*70)
            print(" CROSS-MODEL COMPARISON")
            print("="*70)
            
            for model in [ModelFamily.GPT4O, ModelFamily.CLAUDE_35_SONNET]:
                print(f"\n🤖 {model.value}")
                prompt_text = system.get_prompt_for_model("prompt_001", model.value)
                if prompt_text:
                    response = system.gateway.call_llm(
                        model_family=model.value,
                        prompt=prompt_text,
                        input_data={"query": query}
                    )
                    print(f"Response: {json.dumps(response, indent=2)}")
                else:
                    print("  No version available - would need to translate first")
        
        elif choice == "8":
            main()
        
        elif choice == "9":
            print("\n👋 Goodbye!")
            break
        
        else:
            print(" Invalid choice. Please select 1-9.")


def run_unit_tests():
    """
    Run unit tests for all components
    """
    print("\n" + "="*70)
    print(" RUNNING UNIT TESTS")
    print("="*70)
    
    system = PromptManagementSystem()
    
    # Test 1: Prompt Registry
    print("\n[TEST 1] Prompt Registry")
    prompt = system.registry.get_prompt("prompt_001")
    assert prompt is not None, "Failed to retrieve prompt"
    assert prompt.name == "Customer Query Classification", "Incorrect prompt name"
    print(" PASSED")
    
    # Test 2: Model Profiles
    print("\n[TEST 2] Model Profiles")
    assert ModelFamily.GPT4O.value in MODEL_PROFILES, "GPT-4o profile missing"
    assert ModelFamily.CLAUDE_35_SONNET.value in MODEL_PROFILES, "Claude profile missing"
    print(" PASSED")
    
    # Test 3: Translation
    print("\n[TEST 3] Prompt Translation")
    original = "You are a helpful assistant."
    translated = system.translator.translate_prompt(
        original, 
        ModelFamily.GPT4O.value, 
        ModelFamily.CLAUDE_35_SONNET.value
    )
    assert translated != original, "Translation should modify prompt"
    assert len(translated) > 0, "Translation should not be empty"
    print(" PASSED")
    
    # Test 4: Evaluation
    print("\n[TEST 4] Evaluation Pipeline")
    result = system.evaluator.evaluate_prompt_version(
        prompt.base_prompt,
        ModelFamily.GPT4O.value
    )
    assert result.pass_rate >= 0 and result.pass_rate <= 1, "Invalid pass rate"
    assert len(result.detailed_results) > 0, "No evaluation results"
    print(" PASSED")
    
    # Test 5: Model Switch
    print("\n[TEST 5] Complete Model Switch Workflow")
    success = system.switch_model(
        "prompt_001",
        ModelFamily.LLAMA_3_70B.value,
        auto_approve=True
    )
    assert success, "Model switch should succeed"
    version = system.registry.get_version("prompt_001", ModelFamily.LLAMA_3_70B.value)
    assert version is not None, "New version should be created"
    print(" PASSED")
    
    print("\n" + "="*70)
    print(" ALL TESTS PASSED")
    print("="*70)


def benchmark_models():
    """
    Benchmark different models on the same prompts
    """
    print("\n" + "="*70)
    print("⚡ MODEL BENCHMARKING")
    print("="*70)
    
    system = PromptManagementSystem()
    
    models_to_test = [
        ModelFamily.GPT4O.value,
        ModelFamily.CLAUDE_35_SONNET.value,
        ModelFamily.LLAMA_3_70B.value
    ]
    
    results = {}
    
    for model in models_to_test:
        print(f"\n Benchmarking {model}...")
        
        # Ensure version exists
        version = system.registry.get_version("prompt_001", model)
        if not version:
            system.switch_model("prompt_001", model, auto_approve=True)
            version = system.registry.get_version("prompt_001", model)
        
        # Run evaluation
        prompt_text = version.prompt_text
        eval_result = system.evaluator.evaluate_prompt_version(prompt_text, model)
        
        results[model] = {
            "pass_rate": eval_result.pass_rate,
            "avg_latency": eval_result.avg_latency,
            "cost": version.performance_metrics.get("cost", 0)
        }
    
    # Display comparison
    print("\n" + "="*70)
    print(" BENCHMARK RESULTS")
    print("="*70)
    print(f"{'Model':<25} {'Accuracy':<12} {'Latency':<12} {'Cost':<10}")
    print("-"*70)
    
    for model, metrics in results.items():
        print(f"{model:<25} {metrics['pass_rate']:<12.1%} {metrics['avg_latency']:<12.0f}ms ${metrics['cost']:<10.4f}")
    
    # Find best model
    best_accuracy = max(results.items(), key=lambda x: x[1]['pass_rate'])
    best_latency = min(results.items(), key=lambda x: x[1]['avg_latency'])
    best_cost = min(results.items(), key=lambda x: x[1]['cost'])
    
    print("\n Winners:")
    print(f"  Best Accuracy: {best_accuracy[0]} ({best_accuracy[1]['pass_rate']:.1%})")
    print(f"  Best Latency: {best_latency[0]} ({best_latency[1]['avg_latency']:.0f}ms)")
    print(f"  Best Cost: {best_cost[0]} (${best_cost[1]['cost']:.4f})")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "interactive":
            interactive_demo()
        elif mode == "test":
            run_unit_tests()
        elif mode == "benchmark":
            benchmark_models()
        else:
            print("Usage: python main.py [interactive|test|benchmark]")
    else:
        # Run default demo
        main()
