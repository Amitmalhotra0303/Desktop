"""
LLM-Agnostic Prompt Management System - Proof of Concept
Legacy entry point. Please use main.py or the prompt_management package directly.
"""

from main import main, interactive_demo, run_unit_tests, benchmark_models

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "interactive":
            interactive_demo()
        elif mode == "test":
            run_unit_tests()
        elif mode == "benchmark":
            benchmark_models()
        else:
            print("Usage: python poc.py [interactive|test|benchmark]")
    else:
        # Run default demo
        main()