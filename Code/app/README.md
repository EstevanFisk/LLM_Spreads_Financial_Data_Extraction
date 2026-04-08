# LLM Spreads - Financial Data Extraction App

This directory contains the Streamlit application for extracting structured financial data from PDF reports (10-K, 10-Q, Earnings) using Gemini 2.5 Flash and Vertex AI.

## Project Structure

- **`app.py`**: Main entry point for the Streamlit UI. Handles file uploads, session state, and displaying results.
- **`agents.py`**: Contains the AI logic.
    - `FinancialAgent`: Extracts data based on `schema.json`.
    - `VerificationAgent`: Reviews the extraction against the source text.
- **`parsing.py`**: Handles PDF parsing using `docling` and caching (pickled Markdown).
- **`schema.json`**: Defines the target financial structure.

## Setup & configuration

1.  **Environment Variables**:
    Create a `.env` file in this directory based on `.env.example`:
    ```ini
    GCP_PROJECT_ID=your-project-id
    GCP_REGION=us-central1
    GOOGLE_API_KEY=your-api-key  # Required for Base Model
    VERTEX_ENDPOINT_ID=optional  # Required only for Tuned Model
    ```

2.  **Dependencies**:
    Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the app locally with:
```bash
streamlit run app.py
```

### Features
- **Hybrid Model Support**: Switches between Google AI Studio (Base Model) and Vertex AI (Tuned Model) based on configuration.
- **Agentic Workflow**: Extraction -> Verification loop for higher accuracy.
- **Caching**: Parsed PDFs are cached in `./document_cache` to speed up re-runs.
- **Type Safety**: Automatically converts numeric strings (e.g., "1,234") to actual JSON numbers.
- **Smart OCR Fallback**: If the initial parse returns empty content (common with scanned PDFs), the system automatically retries with full-page OCR enabled to ensure no data is missed.

### Agentic Workflow
The application uses a multi-agent system to ensure data quality and safety:

1.  **🛡️ Security Agent**: Scans the input document for malicious prompts/injections before processing.
2.  **🔍 Financial Agent**: Extracts structured data using the tuned or base model.
3.  **🧐 Verification Agent**: Acts as a "Senior Editor". It reviews the draft from the Financial Agent against the source text and *immediately applies corrections* to the final output (linear flow), rather than sending it back for rework.

```mermaid
graph TD
    Start([<b>User Uploads PDF</b>]) --> Parsing[<b>Docling Parsing</b>]
     Parsing --> Security{<b>Security Agent</b>}
    
    Security -- "Unsafe" --> Alert([<b>Stop & Alert</b>])
    Security -- "Safe" --> Financial[<b>Financial Agent</b>]
    
    Financial --> Verification[<b>Verification Agent</b>]
    
    Verification --> Output([<b>Structured JSON Output</b>])

    style Start fill:#f9f,stroke:#333,stroke-width:2px
    style Parsing fill:#e1f5fe,stroke:#01579b
    style Security fill:#ffcdd2,stroke:#c62828
    style Alert fill:#b71c1c,stroke:#333,stroke-width:2px,color:#fff
    style Financial fill:#e8f5e9,stroke:#2e7d32
    style Verification fill:#fff3e0,stroke:#ef6c00
    style Output fill:#bbf,stroke:#333,stroke-width:2px
```

## Notes
- Ensure you have a valid Google Cloud login (`gcloud auth application-default login`) if using Vertex AI features.
- The `fast-20241231.pdf` file is included as a quick test file.

## Deployment

### Modal
This app is configured for serverless deployment on [Modal](https://modal.com/).

1.  **Install Modal**: `pip install modal`
2.  **Authenticate**: `modal token new`
3.  **Test / Develop (Recommended)**:
    Runs the app ephemerally and streams logs to your terminal. use this to **test if it works**.
    ```bash
    modal serve modal_app.py
    ```
4.  **Deploy (Production)**:
    Creates a persistent URL that runs in the background.
    ```bash
    modal deploy modal_app.py
    ```
