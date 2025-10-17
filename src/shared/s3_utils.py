"""
Utilities for downloading files from S3.
"""
import logging
import os
import tempfile
import requests
from typing import Tuple
from pathlib import Path

logging.basicConfig(level=logging.INFO)


def download_file_from_s3_url(s3_url: str) -> Tuple[str, str]:
    """
    Download a file from an S3 URL to a temporary location.

    Args:
        s3_url: Public S3 URL to download from

    Returns:
        Tuple of (temp_file_path, original_filename)

    Raises:
        Exception: If download fails
    """
    try:
        logging.info(f"Downloading file from S3: {s3_url}")

        # Extract filename from URL
        url_parts = s3_url.split('/')
        original_filename = url_parts[-1] if url_parts else 'resume.pdf'

        # Get file extension
        file_extension = Path(original_filename).suffix or '.pdf'

        # Download the file
        response = requests.get(s3_url, stream=True, timeout=30)
        response.raise_for_status()

        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    temp_file.write(chunk)
            temp_path = temp_file.name

        logging.info(f"Downloaded file to: {temp_path}")
        return temp_path, original_filename

    except requests.exceptions.RequestException as e:
        logging.error(f"Failed to download file from S3: {e}")
        raise Exception(f"Failed to download file from S3: {e}")
    except Exception as e:
        logging.error(f"Error downloading file: {e}")
        raise


def cleanup_temp_file(file_path: str):
    """
    Clean up temporary file.

    Args:
        file_path: Path to temporary file
    """
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
            logging.info(f"Cleaned up temporary file: {file_path}")
    except Exception as e:
        logging.warning(f"Failed to cleanup temp file {file_path}: {e}")
