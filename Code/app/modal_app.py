import modal
import os
import subprocess
import shlex


def download_models():
    """Triggers download of Docling models during build time."""
    from docling.document_converter import DocumentConverter
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    
    # Initialize with default options to ensure core models are cached
    # We also trigger OCR model download if needed
    DocumentConverter()

# 1. Define the Container Image & Dependencies
# We include system libraries for OpenCV/OCR (libgl1, etc.) and pip packages.
image = (
    modal.Image.debian_slim(python_version="3.12")
    # System dependencies for Docling & OpenCV
    .apt_install("libgl1", "libglib2.0-0", "fonts-liberation", "libxml2-dev", "libxslt-dev")
    .pip_install(
        # Core App Dependencies
        "streamlit>=1.30.0",
        "pandas<3.0.0", # docling/google specific constraints
        "python-dotenv",
        "google-cloud-aiplatform>=1.63.0",
        "google-generativeai>=0.8.0", # Prevent backtracking to ancient versions
        "docling",
        "extra-streamlit-components",
        "pydantic<2.10", # From reference: CRASH FIX
        
        # Robustness / Docling Dependencies (from reference)
        "opencv-python-headless",
        "python-bidi",
        "lxml",
        "rapidocr-onnxruntime",
        "pypdfium2"
    )
    # Pre-download Docling models during build to speed up cold starts
    .run_function(download_models)
    # Mount the local directory (Code/app) to /root in the container
    .add_local_dir(".", remote_path="/root")
)

# 2. Define the Modal App
# We check for a local .env file to load secrets securely.
app = modal.App(
    "llm-spreads-app",
    secrets=[modal.Secret.from_dotenv()]
)

# 3. Define the Web Server Function
@app.function(
    image=image,
    timeout=600,   # 10 minutes timeout for long extractions
    max_containers=1, # Limit: 1 container (no auto-scaling to 3+) for cost control
    allow_concurrent_inputs=100, # Allow multiple sessions on one container (Streamlit handles concurrency)
    gpu="L4",      # Enable L4 GPU for faster OCR
)
@modal.web_server(port=8501)
def run():
    """
    Runs the Streamlit app.
    """
    target = shlex.quote("app.py")
    cmd = f"streamlit run {target} --server.port 8501 --server.enableCORS=false --server.enableXsrfProtection=false --server.headless=true"
    subprocess.Popen(cmd, shell=True)
