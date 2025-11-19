#!/usr/bin/env python
"""
WH Question Classification Script
Classifies generated questions as WH or other types across all prediction files.
Usage: python -m src.evaluation.wh_evaluation.classify_wh_questions --preset ptt5
       python -m src.evaluation.wh_evaluation.classify_wh_questions --input_dir data/outputs/llms --output_file results.csv
"""

import os
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict

from .classifier import classify_question

# Presets matching evaluate_with_presets.py structure
PRESETS = {
    "llms": {
        "input_dir": "data/outputs/llms",
        "output_file": "data/outputs/llms_wh_classification.csv",
        "file_pattern": "*_predictions.json",
        "parser": "llms",
    },
    "pretrained": {
        "input_dir": "data/outputs/pretrained",
        "output_file": "data/outputs/pretrained_wh_classification.csv",
        "file_pattern": "*_predictions.json",
        "parser": "pretrained",
    },
    "finetuned": {
        "input_dir": "data/outputs/finetuned",
        "output_file": "data/outputs/finetuned_wh_classification.csv",
        "file_pattern": "*_predictions.json",
        "parser": "finetuned",
    },
    "ptt5": {
        "input_dir": "data/outputs/ptt5",
        "output_file": "data/outputs/ptt5_wh_classification.csv",
        "file_pattern": "*_predictions.json",
        "parser": "ptt5",
    },
    "cross_dataset": {
        "input_dir": "data/outputs/cross_dataset",
        "output_file": "data/outputs/cross_dataset_wh_classification.csv",
        "file_pattern": "*_predictions.json",
        "parser": "cross_dataset",
    },
    "all": {
        "input_dir": "data/outputs",
        "output_file": "data/outputs/wh_classification_results.csv",
        "file_pattern": "*_predictions.json",
        "parser": "auto",
    },
}


def normalize_prompt_type(prompt_type: str) -> str:
    """Normalize prompt type names to consistent format."""
    mapping = {
        "in_ctx_ans_out_question": "context_and_answer",
        "in_ctx_out_question": "context_only",
        "in_ctx_out_question_answer": "generate_qa_pair",
        "context_and_answer": "context_and_answer",
        "context_only": "context_only",
        "generate_qa_pair": "generate_qa_pair",
    }
    return mapping.get(prompt_type, prompt_type)


def normalize_dataset_name(dataset: str) -> str:
    """Normalize dataset names to consistent format."""
    mapping = {
        "FairytaleQA-translated-ptBR": "FairytaleQA",
        "fairytale_pt_br_qa": "FairytaleQA",
        "pira": "pira",
        "squad2-pt-br-no-impossible-questions": "SQuAD",
        "squad_pt_v2": "SQuAD",
    }
    return mapping.get(dataset, dataset)


def parse_llms_path(file_path: Path) -> Dict[str, str]:
    """Parse LLMs directory structure: llms/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if "llms" in parts:
        idx = parts.index("llms")
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace("_predictions", "")
    else:
        result = {"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"}

    return result


def parse_pretrained_path(file_path: Path) -> Dict[str, str]:
    """Parse pretrained structure: pretrained/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if "pretrained" in parts:
        idx = parts.index("pretrained")
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace("_predictions", "")
    else:
        result = {"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"}

    return result


def parse_ptt5_path(file_path: Path) -> Dict[str, str]:
    """Parse PTT5 structure: ptt5/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if "ptt5" in parts:
        idx = parts.index("ptt5")
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace("_predictions", "")
    else:
        result = {"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"}

    return result


def parse_finetuned_path(file_path: Path) -> Dict[str, str]:
    """Parse finetuned structure: finetuned/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if "finetuned" in parts:
        idx = parts.index("finetuned")
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace("_predictions", "")
    else:
        result = {"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"}

    return result


def parse_cross_dataset_path(file_path: Path) -> Dict[str, str]:
    """Parse cross-dataset structure: cross_dataset/{src_to_tgt}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if "cross_dataset" in parts:
        idx = parts.index("cross_dataset")
        cross_folder = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["dataset"] = cross_folder
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace("_predictions", "")
    else:
        result = {"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"}

    return result


def auto_detect_parser(file_path: Path):
    """Auto-detect which parser to use based on path."""
    path_str = str(file_path)
    if "llms" in path_str:
        return parse_llms_path
    elif "cross_dataset" in path_str:
        return parse_cross_dataset_path
    elif "ptt5" in path_str:
        return parse_ptt5_path
    elif "finetuned" in path_str:
        return parse_finetuned_path
    else:
        return parse_pretrained_path


def classify_file(file_path: Path) -> Dict:
    """Classify questions in a single prediction file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not data:
            return None

        # Extract and classify questions
        classifications = []
        for item in data:
            question = item.get("generated_question", "")
            if question:
                classifications.append(classify_question(question))

        # Count results
        total = len(classifications)
        wh_count = classifications.count("WH")
        other_count = classifications.count("other")

        return {
            "total": total,
            "wh_count": wh_count,
            "other_count": other_count,
            "wh_percentage": (wh_count / total * 100) if total > 0 else 0,
            "other_percentage": (other_count / total * 100) if total > 0 else 0,
        }

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Classify WH questions in model predictions"
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(PRESETS.keys()),
        help="Use a predefined preset configuration",
    )
    parser.add_argument(
        "--input_dir", type=str, help="Input directory (overrides preset)"
    )
    parser.add_argument(
        "--output_file", type=str, help="Output CSV file (overrides preset)"
    )
    parser.add_argument(
        "--file_pattern",
        type=str,
        default="*_predictions.json",
        help="File pattern to search for",
    )
    args = parser.parse_args()

    # Determine configuration
    if args.preset:
        preset = PRESETS[args.preset]
        input_dir = Path(args.input_dir or preset["input_dir"])
        output_file = args.output_file or preset["output_file"]
        file_pattern = preset["file_pattern"]
        parser_type = preset["parser"]
    else:
        if not args.input_dir:
            print("Error: Must specify either --preset or --input_dir")
            return
        input_dir = Path(args.input_dir)
        output_file = args.output_file or "wh_classification_results.csv"
        file_pattern = args.file_pattern
        parser_type = "auto"

    # Convert to absolute path
    if not input_dir.is_absolute():
        input_dir = Path.cwd() / input_dir

    print(f"\nInput directory: {input_dir}")
    print(f"Output file: {output_file}")
    print(f"File pattern: {file_pattern}")

    # Find all files
    files = list(input_dir.rglob(file_pattern)) if input_dir.is_dir() else []
    print(f"Found {len(files)} files to process\n")

    if not files:
        print("No files found!")
        return

    # Process each file
    results = []
    for i, file_path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Processing: {file_path.name}")

        # Determine parser
        if parser_type == "auto":
            parser_func = auto_detect_parser(file_path)
        elif parser_type == "llms":
            parser_func = parse_llms_path
        elif parser_type == "ptt5":
            parser_func = parse_ptt5_path
        elif parser_type == "finetuned":
            parser_func = parse_finetuned_path
        elif parser_type == "cross_dataset":
            parser_func = parse_cross_dataset_path
        else:
            parser_func = parse_pretrained_path

        # Parse path information
        path_info = parser_func(file_path)

        # Classify questions
        classification = classify_file(file_path)

        if classification:
            row = {
                "Dataset": normalize_dataset_name(
                    path_info.get("dataset", "unknown")
                ),
                "Prompt_Type": normalize_prompt_type(
                    path_info.get("prompt_type", "unknown")
                ),
                "Model": path_info.get("model", "unknown"),
                "Total_Questions": classification["total"],
                "WH_Questions": classification["wh_count"],
                "WH_Percentage": round(classification["wh_percentage"], 2),
                "Other_Questions": classification["other_count"],
                "Other_Percentage": round(classification["other_percentage"], 2),
                "File_Path": str(file_path),
            }
            results.append(row)

    # Save results
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(["Dataset", "Prompt_Type", "Model"])

        # Create output directory if needed
        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        df.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to: {output_file}")
    else:
        print("\nNo results to save.")


if __name__ == "__main__":
    main()
