import streamlit as st
import pandas as pd
import json
import os
from datetime import datetime
from dotenv import load_dotenv
from parsing import DocumentProcessor
from agents import FinancialAgent, VerificationAgent, SecurityAgent

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="LLM Spreads - Financial Extraction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    h1 {
        color: #2c3e50;
    }
    h2 {
        color: #34495e;
        border-bottom: 2px solid #ddd;
        padding-bottom: 10px;
    }
    .uploadedFile {
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 10px;
        background-color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# Application Header
st.title("📊 LLM Spreads: Financial Data Extraction")
st.markdown("Upload a financial report (PDF) to extract structured data using Gemini 2.0 Flash.")

# --------------------------
# SIDEBAR CONFIGURATION
# --------------------------
with st.sidebar:
    # Replace Gemini logo with user logo
    try:
        st.image("logo.png", width=150)
    except Exception:
        st.warning("Logo 'logo.png' not found. Please ensure it is in the app directory.")
        st.image("https://www.gstatic.com/lamda/images/gemini_sparkle_v002_d4735304ff6292a690345.svg", width=50, caption="Placeholder")

    st.header("Configuration")
    
    st.subheader("Model Selection")
    
    # Model Selection Toggle
    model_choice = st.radio(
        "Choose Model:",
        ("Base Model (Gemini 2.0 Flash)", "Tuned Model (spreads_llm2)"),
        index=0
    )
    
    # Logic for Tuned Model Warning
    if model_choice == "Tuned Model (spreads_llm2)":
        st.error("⚠️ Restricted Access Warning")
        st.warning(
            "**Use of this model requires contact with the author to provide you special access.**\n\n"
            "Please select the Base Model if you have not been given permission to run on the tuned version."
        )
        
    st.markdown("---")
    st.info(
        "**Base Model**: General purpose, high speed.\n\n"
        "**Tuned Model**: Specialized for complex financial layouts and schema adherence."
    )
    
    st.markdown("---")
    st.caption(f"App Version 1.1 | {datetime.now().strftime('%Y-%m-%d')}")

# --------------------------
# MAIN CONTENT AREA
# --------------------------

# Initialize Backend Components
doc_processor = DocumentProcessor(cache_dir="document_cache")

# File Uploader Section
st.subheader("1. Document Upload")
st.markdown("Upload a financial report (PDF only) to extract structured data.")
st.markdown("**Note:** Currently supports **CPI Audited or Reviewed financials**.")

# Example File Logic
col_upload, col_example = st.columns([3, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload Financial Report", type=['pdf'])
with col_example:
    st.markdown("<br>", unsafe_allow_html=True) # Spacing
    if st.button("Load Example 📄"):
        example_path = "fast-20241231.pdf" # Assumes file is in local dir
        if os.path.exists(example_path):
            with open(example_path, "rb") as f:
                st.session_state['file_bytes'] = f.read()
                st.session_state['file_name'] = example_path
                st.session_state['markdown_text'] = None # Reset processing
                st.toast("Example file loaded! Now processing...", icon="📂")
        else:
            st.error("Example file 'fast-20241231.pdf' not found in app directory.")

# Determine active file (Upload takes precedence if new, otherwise Example)
active_file_bytes = None
active_file_name = None

if uploaded_file is not None:
    active_file_bytes = uploaded_file.getvalue()
    active_file_name = uploaded_file.name
elif 'file_name' in st.session_state and st.session_state['file_name']:
    active_file_bytes = st.session_state.get('file_bytes')
    active_file_name = st.session_state.get('file_name')

# Processing Logic
if active_file_bytes:
    st.success(f"✅ Active File: **{active_file_name}**")
    
    with st.spinner("Processing Document..."):
        # Determine if we need to re-run processing (e.g. new upload)
        # For simplicity in Streamlit, we just call it. The cache inside doc_processor prevents heavy work.
        markdown_text = doc_processor.convert_to_markdown(active_file_bytes, active_file_name)
        st.session_state['markdown_text'] = markdown_text
        
    doc_processed = True

    # Main Content Grid (Only shown if file is active)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.info(f"**File Details:**\n- Size: {len(active_file_bytes)} bytes")
        
        # Run Extraction Button
        run_pressed = st.button(
            "🚀 Run Extraction", 
            disabled=not doc_processed,
            help="Upload and process a document to enable extraction."
        )
        
        if run_pressed and doc_processed:
            
            # Determine Model Config
            model_name = "gemini-2.0-flash-001"
            tuned_endpoint = None
            
            if model_choice == "Tuned Model (spreads_llm2)":
                tuned_endpoint = os.getenv("VERTEX_ENDPOINT_ID")
                if not tuned_endpoint:
                    st.error("❌ Tuned Model Endpoint ID not found in environment variables.")
                    st.stop()
            
            # --- AGENTIC FLOW ---
            try:
                with st.status("🤖 AI Agents Working...", expanded=True) as status:
                    
                    # 1. Security Guard Agent
                    status.write("🛡️ **Security Agent**: Scanning for malicious prompts...")
                    sec_agent = SecurityAgent(model_name=model_name)
                    safety_result = sec_agent.verify_safety(st.session_state['markdown_text'])
                    
                    if not safety_result.get("is_safe", False):
                        st.error(f"🚨 Security Alert: {safety_result.get('reason', 'Unknown safety issue')}")
                        status.update(label="Extraction Halted: Security Risk Detected", state="error")
                        st.stop()
                    else:
                        status.write("✅ Document Verified Safe.")

                    # 2. Financial Specialist Agent
                    status.write("🔍 **Financial Agent**: Extracting data from document...")
                    fin_agent = FinancialAgent(model_name=model_name, schema_path="schema.json", tuned_model_endpoint=tuned_endpoint)
                    raw_data = fin_agent.extract_data(st.session_state['markdown_text'])
                    status.write("✅ Extraction Complete.")
                    
                    # 3. Verification Agent
                    status.write("🧐 **Verification Agent**: Reviewing data against source...")
                    verifier = VerificationAgent(model_name="gemini-2.0-flash-001") # Verifier always uses base model
                    final_data = verifier.verify_extraction(st.session_state['markdown_text'], raw_data)
                    status.write("✅ Verification Complete.")
                    
                    status.update(label="Extraction & Verification Finished!", state="complete", expanded=False)
                
                st.session_state['extraction_result'] = final_data
                st.toast("Extraction Complete!", icon="🎉")
                
            except Exception as e:
                st.error(f"An error occurred during extraction: {e}")

    with col2:
        # Placeholder for Results
        st.subheader("2. Extraction Results")
        
        if 'extraction_result' in st.session_state:
            result_data = st.session_state['extraction_result']
            
            # Context info about colors
            st.caption("🎨 **Legend**: \n- **Key**: Green\n- **String Value**: Red/Orange (e.g. '1234')\n- **Number Value**: Blue/Green (e.g. 1234)\n*Note: If a number is Red, it means the model extracted it as a text string.*")
            
            # Display JSON structure
            st.json(result_data)
            
            # Export Button
            json_str = json.dumps(result_data, indent=4)
            st.download_button(
                label="📥 Export to JSON",
                data=json_str,
                file_name=f"{active_file_name.replace('.pdf', '')}_extracted.json",
                mime="application/json"
            )
        else:
            st.info("Click 'Run Extraction' to see results.")

        st.markdown("---")

        st.markdown("### Document Preview")
        
        # Display PDF only if it's the example file (served locally) or if we want to support uploaded files via base64
        # User requested specifically for the example file, possibly to avoid clutter or performance issues with large uploads.
        # However, the base64 approach works for both. We'll stick to supporting both as it's a better UX, 
        # but if the user *only* wants the example, we can add a check.
        # User said: "by view the pdf, I mean the example pdf, not their own."
        
        if active_file_name == "fast-20241231.pdf" and active_file_bytes:
            import base64
            base64_pdf = base64.b64encode(active_file_bytes).decode('utf-8')
            pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="400" type="application/pdf"></iframe>'
            st.markdown(pdf_display, unsafe_allow_html=True)
        elif active_file_bytes:
             st.info("Preview available for Example File only.")
        else:
            st.info("Upload a file or load example to see content.")

else:
    # Empty State Design
    st.info("👆 Please upload a PDF file or use the example to begin.")
    
    # Visual Spacer
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="text-align: center; color: #888;">
            <h3>Ready to Extract?</h3>
            <p>Supported standard: 10-K, 10-Q, Earnings Reports</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
