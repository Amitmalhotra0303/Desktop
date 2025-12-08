# LLM-Agnostic Prompt Management System

## Project Overview
This project is a Proof of Concept (PoC) for a production-ready framework designed to manage prompts across multiple LLM providers (e.g., OpenAI, Anthropic, Meta). It solves the problem of "prompt lock-in" by enabling automatic translation, optimization, and evaluation of prompts when switching between models.

## Core Problem Solved
Different LLMs respond differently to the same prompt. A prompt optimized for GPT-4 might perform poorly on Claude 3.5 Sonnet or Llama 3. Manual re-engineering is time-consuming and error-prone. This system automates that process.

## Key Features

### 1. Unified Model Abstraction
The system provides a single interface (`LLMGateway`) to interact with various models. You don't need to worry about the underlying API differences (e.g., `openai.create` vs `anthropic.messages.create`).

### 2. Prompt Registry & Versioning
*   **Centralized Storage:** All prompts are stored in a `PromptRegistry`.
*   **Versioning:** Each prompt tracks its history. You can have `v1_gpt4` and `v2_claude` for the same logical task.
*   **Metadata:** Tracks performance metrics (accuracy, latency, cost) for every version.

### 3. Meta-Prompting (Automatic Translation)
The `PromptTranslator` uses an LLM to rewrite prompts for a target model. It applies knowledge about the target model's preferences:
*   **Claude:** Prefers XML tags, detailed context, and Chain-of-Thought.
*   **Llama:** Prefers concise, direct instruction and specific delimiters like `[INST]`.
*   **GPT-4:** Balanced, follows complex JSON schema instructions well.

### 4. Automated Evaluation Pipeline
Before a translated prompt is deployed, it must pass a Quality Gate. The `EvaluationPipeline`:
*   Uses a "Golden Dataset" of inputs and expected outputs.
*   Runs the new prompt against this dataset.
*   Uses an **"LLM-as-Judge"** to verify if the output matches expectations.
*   Calculates pass rates and latency.

### 5. Deployment Workflows
The system supports controlled rollouts:
*   **Draft -> Testing -> Production** lifecycle.
*   **Approval Gates:** Requires manual or automated approval based on evaluation scores before promoting to production.

## System Architecture

The project is modularized into the `prompt_management` package:

| Module | Purpose |
| :--- | :--- |
| [models.py](prompt_management/models.py) | Defines data structures (`Prompt`, `ModelProfile`) and enums (`ModelFamily`). |
| [registry.py](prompt_management/registry.py) | Manages storage and retrieval of prompts and their versions. |
| [translator.py](prompt_management/translator.py) | Handles the logic for rewriting prompts from Source Model → Target Model. |
| [evaluation.py](prompt_management/evaluation.py) | Runs test cases and generates performance metrics. |
| [gateway.py](prompt_management/gateway.py) | simulating (or making) actual API calls to LLM providers. |
| [system.py](prompt_management/system.py) | The **Orchestrator** that ties everything together into high-level workflows like `switch_model`. |
| [__init__.py](prompt_management/__init__.py) | Package initialization and exports. |

## Example Workflow: Switching Models

1.  **Trigger:** User wants to switch "Customer Query Classifier" from **GPT-4o** to **Claude 3.5 Sonnet**.
2.  **Translate:** System uses `PromptTranslator` to rewrite the prompt. It adds XML tags (`<task>`, `<examples>`) which Claude prefers.
3.  **Evaluate:** System runs the new Claude-optimized prompt against 5 test cases.
4.  **Verify:** If Pass Rate > 85%, the system allows the switch.
5.  **Deploy:** A new `PromptVersion` is created with status `PRODUCTION`.
