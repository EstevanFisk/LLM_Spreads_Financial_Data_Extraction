# 📊 LLM Spreads: End-to-End Financial Data Extraction

**LLM Spreads** is a high-performance pipeline designed to transform unstructured financial PDF reports (10-Ks, 10-Qs, Earnings) into structured, institutional-grade JSON data. 

By combining **Gemini 2.0 Flash**, **Docling** for layout-aware parsing, and a multi-agent verification workflow, this project automates the "spreading" of financial statements with a focus on logical consistency and schema adherence.

---

## 🏗️ Project Architecture

The project is structured into two distinct modules that bridge the gap between model R&D and production deployment:

### 1. Model Tuning & Extraction (`/Code/Model_Tuning`)
The "Laboratory" where the extraction logic is refined.
* **Parsing**: Uses `docling` to convert complex financial PDFs into clean Markdown.
* **Fine-Tuning**: Supervised Fine-Tuning (SFT) of `gemini-2.0-flash-001` on Vertex AI using custom financial datasets.
* **Evaluation**: A rigorous benchmarking suite using `gpt-5.2` as a judge to score models on numeric accuracy, logic, and style.

### 2. Financial Spreads App (`/Code/app`)
The "Product" where the model is surfaced to users.
* **Interface**: A Streamlit-based UI for file uploads and real-time extraction viewing.
* **Agentic Workflow**: A multi-agent system that scans for security threats, extracts data, and performs a "Senior Editor" review of the results.
* **Deployment**: Configured for serverless deployment using **Modal**.

---

## 🤖 Agentic Workflow

To ensure data integrity, the application utilizes a linear agentic flow:



```mermaid
graph TD
    Start([<b>User Uploads PDF</b>]) --> Parsing[<b>Docling Parsing</b>]
    Parsing --> Security{<b>🛡️ Security Agent</b>}
    
    Security -- "Unsafe" --> Alert([<b>Stop & Alert</b>])
    Security -- "Safe" --> Financial[<b>🔍 Financial Agent</b>]
    
    Financial --> Verification[<b>🧐 Verification Agent</b>]
    
    Verification --> Output([<b>✅ Structured JSON Output</b>])

    style Start fill:#f9f,stroke:#333,stroke-width:2px
    style Parsing fill:#e1f5fe,stroke:#01579b
    style Security fill:#ffcdd2,stroke:#c62828
    style Alert fill:#b71c1c,stroke:#333,stroke-width:2px,color:#fff
    style Financial fill:#e8f5e9,stroke:#2e7d32
    style Verification fill:#fff3e0,stroke:#ef6c00
    style Output fill:#bbf,stroke:#333,stroke-width:2px
```

## 📈 Benchmarking Results (Feb 2026)

The tuned model (**spreads_llm2**) was tested against the base Gemini 2.0 Flash model. While the base model is highly capable, the tuned version provides a critical edge in formatting and stylistic alignment.

| Metric | Base Model (Gemini 2.0 Flash) | Tuned Model (`spreads_llm2`) |
| :--- | :---: | :---: |
| **Critical Numeric** | 9.60 | 9.60 |
| **Schema Adherence** | 10.00 | 10.00 |
| **Accounting Logic** | 9.80 | 9.80 |
| **Format/Style** | 9.64 | **9.68** |

---

## 🔮 Future Enhancements

The current prototype demonstrates the core capability. Future development will focus on scaling the system for institutional use:

* **Business Tax Return Integration**: Expand the `docling` parsing and extraction schemas to handle IRS Forms 1120 (Corporations), 1065 (Partnerships), and 1040 Schedule C for small business lending use cases.
* **Dataset Expansion**: Scale the training set from 29 examples to **500+ high-variance financial documents** to improve model resilience against non-standard reporting formats and complex footnotes.
* **Granular Spreading**: Increase the number of extracted data elements to include detailed EBITDA adjustments, full debt schedules, and CAPEX breakdowns to better simulate a professional credit spread.
* **Confidence Scoring**: Implement token-level analysis to provide users with a "confidence score" for every extracted numeric value, highlighting potential anomalies for manual review.

---

## 🛠️ Setup & Usage

### Environment Configuration
Create a `.env` file with the following:
```ini
GCP_PROJECT_ID=your-project-id
GCP_REGION=us-central1
GOOGLE_API_KEY=your-api-key 
VERTEX_ENDPOINT_ID=your-tuned-endpoint-id
```

### Local Development
1. Install dependencies: `pip install -r requirements.txt`
2. Run Streamlit: `streamlit run app.py`

### Deployment
To deploy the application to your website via Modal:
```bash
modal deploy modal_app.py
```

---

## 📂 Sub-Module Documentation
* [Model Tuning Readme](./Code/Model_Tuning/README.md) - Deep dive into training and evaluation.
* [Financial App Readme](./Code/app/README.md) - Details on UI, Agents, and Modal deployment.

