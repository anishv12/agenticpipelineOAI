"""
I/O utilities for loading config, reading CSV input, and writing results.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict[str, Any]:
    """
    Load pipeline configuration from YAML file.
    
    Args:
        path: Path to YAML config file
        
    Returns:
        Dictionary containing configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is malformed
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {path}")
    return config


def load_rows(input_path: str) -> list[dict[str, Any]]:
    """
    Load CSV input file and return rows as list of dictionaries.
    
    Args:
        input_path: Path to input CSV file
        
    Returns:
        List of row dictionaries with column names as keys
        
    Raises:
        FileNotFoundError: If input CSV doesn't exist
        pd.errors.EmptyDataError: If CSV is empty
    """
    csv_path = Path(input_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    
    # Read CSV with pandas, handle various encodings
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        logger.warning(f"UTF-8 decode failed, trying latin-1 encoding")
        df = pd.read_csv(csv_path, encoding='latin-1')
    
    # Convert to list of dicts, replacing NaN with None
    rows = df.where(pd.notna(df), None).to_dict('records')
    
    logger.info(f"Loaded {len(rows)} rows from {input_path}")
    logger.info(f"Columns: {list(df.columns)}")
    
    return rows


def write_model_report(model_rows: list[dict[str, Any]], output_path: str) -> None:
    """
    Write aggregated model statistics to CSV.
    
    Args:
        model_rows: List of dictionaries, one per model, with aggregated metrics
        output_path: Path to output CSV file
    """
    if not model_rows:
        logger.warning("No model rows to write")
        return
    
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame and write
    df = pd.DataFrame(model_rows)
    df.to_csv(output_file, index=False)
    
    logger.info(f"Wrote model report with {len(model_rows)} models to {output_path}")


def write_debug_sample(record: dict[str, Any], output_path: str) -> None:
    """
    Append a single debug record as JSON line to debug output file.
    
    Args:
        record: Dictionary containing detailed per-sample debug information
        output_path: Path to output JSONL file (appended)
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Append as JSON line
    with open(output_file, 'a', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False)
        f.write('\n')
    
    logger.debug(f"Appended debug sample (id={record.get('id')}) to {output_path}")