# LLM Spreads: Model Tuning and Extraction

## Project Overview
This module (`Model_Tuning`) focuses on fine-tuning a Large Language Model (Gemini 2.0 Flash) to reliably extract structured financial data from complex markdown financial reports.

## Core Components

### 1. Data Preparation (PDF Parsing) (`docling_parser.py`)
- **Purpose**: Converts raw PDF financial reports into clean markdown using the `docling` library.
- **Input**: PDFs in `financials/` directory.
- **Output**: Markdown files in `data/raw_markdown/`.

### 2. Dataset Formatting (`prepare_tuning_data.py`)
- **Input**: Markdown financial reports (`data/processed/train_markdown`).
- **Process**: Splits reports into manageable chunks and formats them for the expected extraction schema.
- **Output**: Generates `tuning_data.jsonl`, which is used for supervised fine-tuning.

### 3. Model Tuning
- **Model**: `gemini-2.0-flash-001` (tuned on Vertex AI).
- **Tuned Model Name**: `spreads_llm2`
- **Resource ID**: `projects/${PROJECT_NUMBER}/locations/${LOCATION}/models/${MODEL_ID}`
- **Task**: Supervised Fine-Tuning (SFT) to improve adherence to the JSON schema and extraction accuracy.

### 4. Benchmarking & Evaluation (`evaluate_model.py`)
- **Benchmark**: Compares the Tuned Model (`spreads_llm`) against the Base Model (`gemini-2.0-flash-001`).
- **Judge**: Uses `gpt-5.2` as a judge to evaluate extraction correctness when ground truth is ambiguous.
- **Validation**: uses a strict deduction rubric including formatted scoring for Critical Numeric, Schema Adherence, Accounting Logic, and Format/Style. It also validates logical consistency (e.g., `Net Income = Revenue - Expenses`).
- **Reports**: Generates `comparison_report.md` detailing pass/fail rates and specific errors.
- **Debug Logs**: Saves `benchmark_debug.json` containing raw prompts and model responses for detailed debugging.

### 5. Schema Definition (`schema.json`)
Defines the strict JSON structure for extraction, including fields for Income Statement, Balance Sheet, and Cash Flow.


### 6. Utilities & Debugging
- `requirements.txt`: Project dependencies (updated to include `docling`).
- `evaluate_model.py`: Can be used for testing both tuning and base models.

## Current Status (Feb 2026)
- **Status**: Operational
- **Milestone**: Successfully tuned and evaluated Gemini 2.0 Flash on financial extraction tasks.

## Results & Findings

| Metric | Base Model (`gemini-2.0-flash-001`) | Tuned Model (`spreads_llm`) |
| :--- | :---: | :---: |
| **Critical Numeric** | 9.60 | 9.60 |
| **Schema Adherence** | 10.00 | 10.00 |
| **Accounting Logic** | 9.80 | 9.80 |
| **Format/Style** | 9.64 | **9.68** |

**Key Findings:**
1.  **High Baseline Performance**: Both models achieved perfect scores (10.00) in **Schema Adherence**, indicating the prompts are robust.
2.  **Parity in Core Logic**: Both models performed identically in **Critical Numeric** (9.60) and **Accounting Logic** (9.80), suggesting the base model is already highly capable for this task.
3.  **Tuning Edge**: The Tuned Model showed a slight improvement in **Format/Style** (9.68 vs 9.64), indicating better alignment with specific formatting preferences (e.g., dates, currency symbols).
3.  **Vertex AI Integration**: A critical finding was that **Vertex AI Tuned Models (Gemini)** are *not* serverless in the traditional sense and must be invoked using their **Endpoint Resource Name** via the `GenerativeModel` class, not the `aiplatform.Endpoint.predict()` method.

## Usage
To run the evaluation:
```bash
python evaluate_model.py
```

### Technical Note: Invoking Tuned Gemini Models
To correctly invoke a fine-tuned Gemini model on Vertex AI (as of Feb 2026), do **not** use `endpoint.predict()`. Instead, use the `GenerativeModel` SDK with the full endpoint resource name:

```python
from vertexai.generative_models import GenerativeModel

# Correct Way
endpoint_name = "projects/{PROJECT_ID}/locations/{location}/endpoints/{ENDPOINT_ID}"
model = GenerativeModel(endpoint_name)
response = model.generate_content("Your prompt here")
```
