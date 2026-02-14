import os
import hashlib
import pickle
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Union

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, cache_dir: Union[str, Path] = "./cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # 30 days default cache expiration
        self.cache_expire_days = 30 

    def _generate_hash(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def _is_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        return cache_age < timedelta(days=self.cache_expire_days)

    def _save_to_cache(self, data: str, cache_path: Path):
        with open(cache_path, "wb") as f:
            pickle.dump({
                "timestamp": datetime.now().timestamp(),
                "data": data
            }, f)

    def _load_from_cache(self, cache_path: Path) -> str:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["data"]

    def convert_to_markdown(self, file_path: Path, force_ocr: bool = False) -> str:
        """
        Converts a single file to markdown using Docling.
        Uses caching to avoid re-processing unmodified files.
        """
        try:
            # Generate content-based hash for caching
            with open(file_path, "rb") as f:
                file_content = f.read()
                # Include force_ocr in hash to distinguish processing modes
                hash_content = file_content + str(force_ocr).encode()
                file_hash = self._generate_hash(hash_content)
            
            cache_path = self.cache_dir / f"{file_hash}_md.pkl"

            if self._is_cache_valid(cache_path):
                logger.info(f"Loading markdown from cache: {file_path.name}")
                return self._load_from_cache(cache_path)

            logger.info(f"Processing and converting: {file_path.name} (Force OCR: {force_ocr})")
            
            # Configure Pipeline
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = True 
            pipeline_options.ocr_options = RapidOcrOptions(force_full_page_ocr=force_ocr)
            pipeline_options.do_table_structure = True

            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=pipeline_options,
                        backend=PyPdfiumDocumentBackend
                    )
                }
            )

            result = converter.convert(str(file_path))
            markdown = result.document.export_to_markdown()
            
            # Retry with forced OCR if output is empty
            if not markdown or not markdown.strip():
                logger.warning(f"Output empty for {file_path.name}. Retrying with force_full_page_ocr=True...")
                pipeline_options.ocr_options.force_full_page_ocr = True
                
                # Re-initialize converter with new options
                converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_options=pipeline_options,
                            backend=PyPdfiumDocumentBackend
                        )
                    }
                )
                
                result = converter.convert(str(file_path))
                markdown = result.document.export_to_markdown()

            self._save_to_cache(markdown, cache_path)
            return markdown

        except Exception as e:
            logger.error(f"Failed to process {file_path.name}: {str(e)}")
            raise e

def main():
    # --- Configuration ---
    # Paths relative to this script: LLM_Spreads/Code/Model_Tuning/main.py
    SCRIPT_DIR = Path(__file__).parent
    PROJECT_ROOT = SCRIPT_DIR.parent.parent # LLM_Spreads
    FINANCIALS_DIR = PROJECT_ROOT / "financials"
    
    DATA_DIR = SCRIPT_DIR / "data"
    RAW_MARKDOWN_DIR = DATA_DIR / "raw_markdown"
    TRAIN_DIR = DATA_DIR / "processed" / "train_markdown"
    TEST_DIR = DATA_DIR / "processed" / "test_markdown"

    # Define Test Set Filenames (stems)
    TEST_SET_STEMS = {
        "syy-20240629", 
        "targa_20241231", 
        "ctva-20231231", 
        "psa-20201231x10k", 
        "fast-20241231"
    }
    
    # Files that require forced OCR (e.g. scanned image-only PDFs or mixed PDFs with image tables)
    # detecting them automatically is possible (empty output), but this allows manual overrides.
    FORCE_OCR_FILES = {
        # "example_file_stem",
    }

    # Ensure directories exist
    for d in [RAW_MARKDOWN_DIR, TRAIN_DIR, TEST_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Initialize Processor
    processor = DocumentProcessor(cache_dir=SCRIPT_DIR / "cache")
    
    # Process Files
    if not FINANCIALS_DIR.exists():
        logger.error(f"Financials directory not found at: {FINANCIALS_DIR}")
        return

    files = list(FINANCIALS_DIR.glob("*.pdf")) # Assuming PDFs, add others if needed
    logger.info(f"Found {len(files)} files in {FINANCIALS_DIR}")

    success_count = 0
    
    for file_path in files:
        file_stem = file_path.stem
        logger.info(f"Processing {file_stem}...")

        try:
            # Check if forced OCR is requested for this file
            force_ocr = file_stem in FORCE_OCR_FILES
            
            # 1. Convert to Markdown
            markdown_content = processor.convert_to_markdown(file_path, force_ocr=force_ocr)
            
            # 2. Save to raw_markdown (ALL files)
            raw_output_path = RAW_MARKDOWN_DIR / f"{file_stem}.md"
            with open(raw_output_path, "w", encoding="utf-8") as f:
                f.write(markdown_content)
            
            # 3. Save to Train or Test
            is_test = False
            # Check if stems match exactly or if the list items are substrings
            # The user provided specific strings. We check strict equality or containment.
            # "psa-20201231x10k" looks like a stem.
            if file_stem in TEST_SET_STEMS:
                is_test = True
            
            if is_test:
                dest_path = TEST_DIR / f"{file_stem}.md"
                logger.info(f"-> Assigned to TEST set")
            else:
                dest_path = TRAIN_DIR / f"{file_stem}.md"
                logger.info(f"-> Assigned to TRAIN set")
            
            with open(dest_path, "w", encoding="utf-8") as f:
                f.write(markdown_content)
            
            success_count += 1

        except Exception as e:
            logger.error(f"Error processing {file_stem}: {e}")

    logger.info(f"Processing complete. Successfully processed {success_count}/{len(files)} files.")

if __name__ == "__main__":
    main()
