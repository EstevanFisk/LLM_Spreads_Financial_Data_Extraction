
import os
import sys
import json
import time
import glob
import logging
import asyncio
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel
# TextGenerationModel is unused
# OperationalSafetySettings removed due to ImportError
from google.cloud import aiplatform
from openai import OpenAI
import pandas as pd

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# --- Configuration ---
PROJECT_ID = os.getenv("GCP_PROJECT_ID", "spreads-llm")
LOCATION = os.getenv("GCP_REGION", "us-central1")
BASE_MODEL_ID = os.getenv("BASE_MODEL_NAME", "gemini-2.0-flash-001")
TUNED_MODEL_DISPLAY_NAME = os.getenv("TUNED_MODEL_NAME", "spreads_llm2")
ENDPOINT_ID = os.getenv("VERTEX_ENDPOINT_ID") # Must be set in .env
TEST_DATA_DIR = "data/processed/test_markdown"
GOLD_DATA_DIR = "data/gold_test"
BENCHMARK_CONFIG_FILE = "test_benchmark.json"
SCHEMA_FILE = "schema.json"
BENCHMARK_CONFIG_FILE = "test_benchmark.json"
SCHEMA_FILE = "schema.json"
REPORT_FILE = "comparison_report.md"
DEBUG_LOG_FILE = "benchmark_debug.json"

# --- Validation ---
if not os.getenv("OPENAI_API_KEY"):
    print("Missing OpenAI Key. Please check your .env file.")
    sys.exit(1)

if not ENDPOINT_ID:
    print("Missing VERTEX_ENDPOINT_ID. Please check your .env file.")
    sys.exit(1)

if not os.path.exists(BENCHMARK_CONFIG_FILE):
    print(f"Missing {BENCHMARK_CONFIG_FILE}. Please ensure it exists.")
    sys.exit(1)

if not os.path.exists(SCHEMA_FILE):
    print(f"Missing {SCHEMA_FILE}. Please ensure it exists.")
    sys.exit(1)

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)

class ModelEvaluator:
    def __init__(self):
        self.openai_client = OpenAI()
        self.schema = self._load_json(SCHEMA_FILE)
        self.benchmark_config = self._load_json(BENCHMARK_CONFIG_FILE)
        self.base_model = GenerativeModel(BASE_MODEL_ID)
        self.tuned_model_endpoint: Optional[str] = None
        self.tuned_model_object: Optional[GenerativeModel] = None

    def _load_json(self, filepath: str) -> Any:
        with open(filepath, 'r') as f:
            return json.load(f)

    def deploy_tuned_model(self):
        """Connects to the existing deployed endpoint."""
        logger.info(f"Connecting to endpoint ID: {ENDPOINT_ID}")
        
        try:
            # Construct the full resource name for the endpoint
            # For Gemini on Vertex AI, we wrap the ENDPOINT resource name in GenerativeModel
            endpoint_name = f"projects/{PROJECT_ID}/locations/{LOCATION}/endpoints/{ENDPOINT_ID}"
            self.tuned_model_endpoint = endpoint_name
            self.tuned_model_object = GenerativeModel(endpoint_name)
            logger.info(f"Connected to Endpoint: {self.tuned_model_endpoint}")
            return self.tuned_model_endpoint
        except Exception as e:
            logger.error(f"Failed to connect to endpoint: {e}")
            raise

    def undeploy_cleanup(self):
        """Cleanup."""
        # No actual undeployment needed since we are just connecting to an existing endpoint
        pass

    def generate_prompt(self, markdown_content: str, year: str) -> str:
        # Load schema definition for prompt
        schema_str = json.dumps(self.schema, indent=4)
        prompt = f"""You are a financial analyst. Extract financial data for the fiscal year {year} from the following financial report text.
        
You must output the data in strict JSON format extracting the exact fields defined in the schema below.
Ensure all calculations defined in the schema (like Gross Profit = Revenue - COGS) are accurate if raw data allows.

Target Schema:
{schema_str}

Financial Report Text:
{markdown_content}
"""
        return prompt

    def query_base_model(self, prompt: str) -> tuple[Dict, str]:
        """Query the base (serverless) model."""
        try:
            response = self.base_model.generate_content(prompt)
            text = response.text.strip()
            raw_text = text
            if text.startswith("```json"):
                text = text[7:-3]
            elif text.startswith("```"):
                text = text[3:-3]
            return json.loads(text.strip()), raw_text
        except Exception as e:
            logger.error(f"Base model query failed: {e}")
            return {"error": str(e)}, str(e)

    def query_tuned_model(self, prompt: str) -> tuple[Dict, str]:
        """Query the tuned model via Endpoint."""
        if not self.tuned_model_object:
            return {"error": "Tuned model endpoint not connected"}, "Error: disconnected"
        
        try:
            # Use generate_content on the GenerativeModel configured with endpoint
            # Minimalist config to avoid conflicts/errors
            response = self.tuned_model_object.generate_content(
                prompt,
                generation_config={"temperature": 0.0, "max_output_tokens": 2048}
            )
            
            text = response.text.strip()
            raw_text = text
            logger.info(f"Raw Tuned Model Response (First 500 chars): {text[:500]}")
            
            # Standard JSON cleaning logic
            if text.startswith("```json"):
                text = text[7:-3]
            elif text.startswith("```"):
                text = text[3:-3]
            
            parsed_json = json.loads(text.strip())
            logger.info(f"Parsed JSON keys: {list(parsed_json.keys())}")
            return parsed_json, raw_text
        except Exception as e:
            logger.error(f"Tuned model query failed: {e}")
            if hasattr(e, 'message'):
                logger.error(f"Error message: {e.message}")
            return {"error": str(e)}, str(e)


    def evaluate_with_judge(self, gold_data: Dict, model_output: Dict, year: str) -> Dict:
        """Asks GPT-5.2 to grade the extraction."""
        
        judge_prompt = f"""You are an expert financial auditor. Compare the extracted JSON data with the Gold Standard data for the year {year}.

Gold Standard:
{json.dumps(gold_data, indent=2)}

Model Extraction:
{json.dumps(model_output, indent=2)}

You must evaluate the Model Extraction based on the following Strict Deduction Rubric.
Start with a perfect score of 10.0 for each category (except Gross Profit Logic which is Pass/Fail).
Apply deductions for every error found.

Rubric:
1. Critical Numeric (Target: 10.0)
   - "Any mismatch in extracted financial figures (Revenue, Net Income, etc.)."
   - Penalty: -2.0 per error
   - Impact: Critical: Provides false financial insights.

2. Schema & Structural (Target: 10.0)
   - "Missing keys, incorrect JSON hierarchy, or modified key names."
   - Penalty: -2.0 per error
   - Impact: Critical: Causes downstream code failure.

3. Accounting/Logic (Target: 10.0)
   - "Selecting wrong line items (e.g., Sysco mezzanine equity) or math inconsistencies."
   - Penalty: -1.0 per error
   - Impact: High: Indicates poor "Financial Analyst" reasoning.

4. Format/Style (Target: 10.0)
   - "Using 'December' vs '12' or 'USD' vs '$'."
   - Penalty: -0.2 per error
   - Impact: Low: Aesthetic/Standardization mismatch.

5. Gross Profit Logic (Pass/Fail)
   - Check if Gross Profit = Total Revenue - Cost of Goods Sold (or similar logic implied by the data).
   - If explicit Gross Profit is provided in Gold, does Model match?

Chain of Thought Requirement:
Before providing the final score, you must output a 'Deduction Ledger' list. 
For every error found, cite the Category from the rubric and the specific value. 
Subtract the total penalties from 10.0 for each category (minimum score is 0).

Output Format (JSON only):
{{
    "deduction_ledger": [
        {{"category": "Critical Numeric", "error_description": "Revenue match mismatch: 100 vs 101", "penalty": -2.0}},
        ...
    ],
    "numeric_score": <float>,
    "schema_score": <float>,
    "accounting_score": <float>,
    "format_score": <float>,
    "gross_profit_logic": "<Pass/Fail>",
    "reasoning": "<brief explanation of the final verdict>"
}}
"""
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-5.2",
                messages=[{"role": "user", "content": judge_prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            logger.error(f"Judge evaluation failed: {e}")
            return {
                "numeric_score": 0, 
                "schema_score": 0, 
                "accounting_score": 0, 
                "format_score": 0,
                "gross_profit_logic": "Fail", 
                "error": str(e)
            }

    def run_benchmark(self):
        results = []
        debug_logs = []

        print(f"Starting benchmark on {len(self.benchmark_config)} test cases...")
        
        for item in self.benchmark_config:
            md_file = item['markdown_file']
            gold_file = item['gold_file']
            year = item['prompt_year']
            
            md_path = os.path.join(TEST_DATA_DIR, md_file)
            gold_path = os.path.join(GOLD_DATA_DIR, gold_file)
            
            if not os.path.exists(md_path) or not os.path.exists(gold_path):
                logger.warning(f"Skipping {md_file}: Files not found.")
                continue
                
            with open(md_path, 'r', encoding='utf-8') as f:
                md_content = f.read()
            with open(gold_path, 'r', encoding='utf-8') as f:
                gold_data = json.load(f)
                
            prompt = self.generate_prompt(md_content, year)
            
            # Base Model
            logger.info(f"Testing Base Model on {md_file}...")
            base_output, base_raw = self.query_base_model(prompt)
            base_eval = self.evaluate_with_judge(gold_data, base_output, year)
            
            # Tuned Model
            logger.info(f"Testing Tuned Model on {md_file}...")
            tuned_output, tuned_raw = self.query_tuned_model(prompt)
            tuned_eval = self.evaluate_with_judge(gold_data, tuned_output, year)
            
            results.append({
                "file": md_file,
                "base_numeric": base_eval.get('numeric_score', 0),
                "base_schema": base_eval.get('schema_score', 0),
                "base_accounting": base_eval.get('accounting_score', 0),
                "base_format": base_eval.get('format_score', 0),
                "base_gross_profit": base_eval.get('gross_profit_logic', 'Fail'),
                
                "tuned_numeric": tuned_eval.get('numeric_score', 0),
                "tuned_schema": tuned_eval.get('schema_score', 0),
                "tuned_accounting": tuned_eval.get('accounting_score', 0),
                "tuned_format": tuned_eval.get('format_score', 0),
                "tuned_gross_profit": tuned_eval.get('gross_profit_logic', 'Fail'),
                
                "base_reason": base_eval.get('reasoning', '').replace('\n', ' '),
                "tuned_reason": tuned_eval.get('reasoning', '').replace('\n', ' ')
            })

            # Collect debug info
            debug_logs.append({
                "file": md_file,
                "year": year,
                "prompt": prompt,
                "gold_data": gold_data,
                "base_model": {
                    "raw_response": base_raw,
                    "parsed_response": base_output,
                    "evaluation": base_eval
                },
                "tuned_model": {
                    "raw_response": tuned_raw,
                    "parsed_response": tuned_output,
                    "evaluation": tuned_eval
                }
            })
            
        # Save Debug Logs
        with open(DEBUG_LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(debug_logs, f, indent=4)
        print(f"Debug logs saved to {DEBUG_LOG_FILE}")

        return results

    def save_report(self, results):
        df = pd.DataFrame(results)
        if df.empty:
            print("No results to report.")
            return

        avg_base_acc = df['base_numeric'].mean()
        avg_tuned_acc = df['tuned_numeric'].mean()
        
        report = f"# Model Comparison Report\n\n"
        report += f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += f"**Test Cases:** {len(results)}\n\n"
        
        report += "## Summary Scores (Average 0-10)\n"
        report += f"| Metric | Base Model ({BASE_MODEL_ID}) | Tuned Model ({TUNED_MODEL_DISPLAY_NAME}) |\n"
        report += f"| :--- | :---: | :---: |\n"
        report += f"| Critical Numeric (Acc) | {df['base_numeric'].mean():.2f} | {df['tuned_numeric'].mean():.2f} |\n"
        report += f"| Schema Adherence | {df['base_schema'].mean():.2f} | {df['tuned_schema'].mean():.2f} |\n"
        report += f"| Accounting Logic | {df['base_accounting'].mean():.2f} | {df['tuned_accounting'].mean():.2f} |\n"
        report += f"| Format/Style | {df['base_format'].mean():.2f} | {df['tuned_format'].mean():.2f} |\n\n"
        
        report += "## Detailed Results\n"
        report += df.to_markdown(index=False)
        
        with open(REPORT_FILE, 'w') as f:
            f.write(report)
        print(f"Report saved to {REPORT_FILE}")

def main():
    evaluator = ModelEvaluator()
    
    try:
        # Deploy (Connect)
        evaluator.deploy_tuned_model()
        
        # Run
        results = evaluator.run_benchmark()
        
        # Report
        evaluator.save_report(results)
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        evaluator.undeploy_cleanup()

if __name__ == "__main__":
    main()
