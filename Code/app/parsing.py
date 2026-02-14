import os
import hashlib
import pickle
import logging
from pathlib import Path
from typing import Optional, Union
from datetime import datetime, timedelta

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, cache_dir: Union[str, Path] = "./document_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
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

    def convert_to_markdown(self, file_content: bytes, filename: str) -> str:
        """
        Converts PDF bytes to markdown using Docling.
        Uses caching to avoid re-processing unmodified files.
        """
        try:
            # Generate hash for caching
            file_hash = self._generate_hash(file_content)
            cache_path = self.cache_dir / f"{file_hash}_md.pkl"

            if self._is_cache_valid(cache_path):
                logger.info(f"Loading markdown from cache for file: {filename}")
                return self._load_from_cache(cache_path)

            logger.info(f"Processing and converting new file: {filename}")
            
            # Write bytes to a temporary file because Docling expects a file path
            temp_pdf_path = self.cache_dir / f"temp_{file_hash}.pdf"
            with open(temp_pdf_path, "wb") as f:
                f.write(file_content)

            try:
                # Configure Pipeline
                pipeline_options = PdfPipelineOptions()
                pipeline_options.do_ocr = True
                pipeline_options.ocr_options = RapidOcrOptions(force_full_page_ocr=False)
                pipeline_options.do_table_structure = True

                converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_options=pipeline_options,
                            backend=PyPdfiumDocumentBackend
                        )
                    }
                )

                result = converter.convert(str(temp_pdf_path))
                markdown = result.document.export_to_markdown()

                # Retry with FORCE OCR if output is empty
                if not markdown or not markdown.strip():
                    logger.warning(f"Output empty for {filename}. Retrying with force_full_page_ocr=True...")
                    pipeline_options.ocr_options.force_full_page_ocr = True
                    
                    # Re-initialize converter
                    converter = DocumentConverter(
                        format_options={
                            InputFormat.PDF: PdfFormatOption(
                                pipeline_options=pipeline_options,
                                backend=PyPdfiumDocumentBackend
                            )
                        }
                    )
                    
                    result = converter.convert(str(temp_pdf_path))
                    markdown = result.document.export_to_markdown()

                # Save to cache
                self._save_to_cache(markdown, cache_path)
                return markdown

            finally:
                # Cleanup temp file
                if temp_pdf_path.exists():
                    os.remove(temp_pdf_path)

        except Exception as e:
            logger.error(f"Failed to process {filename}: {str(e)}")
            raise e
