#!/usr/bin/env python
"""
Simplified evaluation script with presets for different model types.
Usage: python evaluate_with_presets.py --preset llms
       python evaluate_with_presets.py --input_dir custom/path --output_file results.csv
"""

import os
import json
import argparse
import pandas as pd
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Dict, Optional
# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from evaluation_measures import compute_eval_metrics


@dataclass
class EvaluationPreset:
    """Configuration for a specific evaluation type"""
    name: str
    input_dir: str
    output_file: str
    file_pattern: str
    path_parser: str  # Function name to use for parsing paths


# Define presets for different evaluation scenarios
PRESETS = {
    "llms": EvaluationPreset(
        name="LLMs",
        input_dir="data/outputs/llms",
        output_file="data/outputs/llms_evaluation_results.csv",
        file_pattern="*.json",  # No _predictions suffix
        path_parser="parse_llms_path"
    ),
    "pretrained": EvaluationPreset(
        name="Pretrained",
        input_dir="data/outputs/pretrained",
        output_file="data/outputs/pretrained_evaluation_results.csv",
        file_pattern="*_predictions.json",
        path_parser="parse_pretrained_path"
    ),
    "ptt5": EvaluationPreset(
        name="PTT5",
        input_dir="data/outputs/ptt5",
        output_file="data/outputs/ptt5_evaluation_results.csv",
        file_pattern="*_predictions.json",
        path_parser="parse_ptt5_path"
    ),
    "cross_dataset": EvaluationPreset(
        name="Cross-Dataset",
        input_dir="data/outputs/cross_dataset",
        output_file="data/outputs/cross_dataset_evaluation_results.csv",
        file_pattern="*_predictions.json",
        path_parser="parse_cross_dataset_path"
    )
}


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Evaluate model outputs with simplified presets"
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(PRESETS.keys()),
        help="Use a predefined preset configuration"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        help="Input directory (overrides preset)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="Output CSV file (overrides preset)"
    )
    parser.add_argument(
        "--file_pattern",
        type=str,
        default="*.json",
        help="File pattern to search for (default: *.json)"
    )
    return parser.parse_args()


def normalize_prompt_type(prompt_type: str) -> str:
    """Normalize prompt type names to consistent format"""
    mapping = {
        # PTT5/Cross-dataset naming -> Standard naming
        "in_ctx_ans_out_question": "context_and_answer",
        "in_ctx_out_question": "context_only",
        "in_ctx_out_question_answer": "generate_qa_pair",
        # Keep standard naming
        "context_and_answer": "context_and_answer",
        "context_only": "context_only",
        "generate_qa_pair": "generate_qa_pair"
    }
    return mapping.get(prompt_type, prompt_type)


def parse_llms_path(file_path: Path) -> Dict[str, str]:
    """Parse LLMs directory structure: llms/{dataset}/{prompt_type}/{model}.json"""
    parts = file_path.parts
    result = {"source_dataset": None, "target_dataset": None}

    if 'llms' in parts:
        idx = parts.index('llms')
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem
    else:
        result.update({"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"})

    return result


def parse_pretrained_path(file_path: Path) -> Dict[str, str]:
    """Parse pretrained structure: pretrained/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {"source_dataset": None, "target_dataset": None}

    if 'pretrained' in parts:
        idx = parts.index('pretrained')
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace('_predictions', '')
    else:
        result.update({"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"})

    return result


def parse_ptt5_path(file_path: Path) -> Dict[str, str]:
    """Parse PTT5 structure: ptt5/{dataset}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {"source_dataset": None, "target_dataset": None}

    if 'ptt5' in parts:
        idx = parts.index('ptt5')
        result["dataset"] = parts[idx + 1] if idx + 1 < len(parts) else "unknown"
        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace('_predictions', '')
    else:
        result.update({"prompt_type": "unknown", "dataset": "unknown", "model": "unknown"})

    return result


def parse_cross_dataset_path(file_path: Path) -> Dict[str, str]:
    """Parse cross-dataset structure: cross_dataset/{src_to_tgt}/{prompt_type}/{model}_predictions.json"""
    parts = file_path.parts
    result = {}

    if 'cross_dataset' in parts:
        idx = parts.index('cross_dataset')
        cross_folder = parts[idx + 1] if idx + 1 < len(parts) else "unknown"

        # Parse source and target from folder name
        if "_to_" in cross_folder:
            source, target = cross_folder.split("_to_", 1)
            result["source_dataset"] = source
            result["target_dataset"] = target
            result["dataset"] = cross_folder
        else:
            result["source_dataset"] = cross_folder
            result["target_dataset"] = "unknown"
            result["dataset"] = cross_folder

        result["prompt_type"] = parts[idx + 2] if idx + 2 < len(parts) else "unknown"
        result["model"] = file_path.stem.replace('_predictions', '')
    else:
        result.update({
            "prompt_type": "unknown",
            "dataset": "unknown",
            "model": "unknown",
            "source_dataset": None,
            "target_dataset": None
        })

    return result


def evaluate_file(file_path: Path, prompt_type: str) -> Optional[Dict]:
    """Evaluate a single file and return metrics"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not data:
            return None

        metrics = {}
        normalized_prompt = normalize_prompt_type(prompt_type)

        # Extract questions and compute metrics
        ref_questions = [item.get("reference_question", "") or "" for item in data]
        gen_questions = [item.get("generated_question", "") or "" for item in data]

        question_metrics = compute_eval_metrics(ref_questions, gen_questions)
        for key, value in question_metrics.items():
            metrics[f"question_{key}"] = value

        # If QA pair, also evaluate answers
        if normalized_prompt == "generate_qa_pair":
            ref_answers = [item.get("reference_answer", "") or "" for item in data]
            gen_answers = [item.get("generated_answer", "") or "" for item in data]

            answer_metrics = compute_eval_metrics(ref_answers, gen_answers)
            for key, value in answer_metrics.items():
                metrics[f"answer_{key}"] = value

        return metrics

    except Exception as e:
        print(f"Error evaluating {file_path}: {e}")
        return None


def main():
    args = parse_args()

    # Determine configuration
    if args.preset:
        preset = PRESETS[args.preset]
        input_dir = Path(args.input_dir or preset.input_dir)
        output_file = args.output_file or preset.output_file
        file_pattern = preset.file_pattern
        parser_func = globals()[preset.path_parser]
        print(f"\nUsing preset: {preset.name}")
    else:
        # Manual configuration
        input_dir = Path(args.input_dir)
        output_file = args.output_file
        file_pattern = args.file_pattern
        # Auto-detect parser based on path
        if "llms" in str(input_dir):
            parser_func = parse_llms_path
        elif "cross" in str(input_dir):
            parser_func = parse_cross_dataset_path
        elif "ptt5" in str(input_dir):
            parser_func = parse_ptt5_path
        else:
            parser_func = parse_pretrained_path
        print(f"\nManual configuration")

    print(f"Input directory: {input_dir}")
    print(f"Output file: {output_file}")
    print(f"File pattern: {file_pattern}")

    # Find all files
    # Convert relative paths to absolute if needed
    if not input_dir.is_absolute():
        input_dir = Path.cwd() / input_dir

    # Use glob for non-recursive patterns, rglob for recursive
    if "**" in file_pattern:
        files = list(input_dir.rglob(file_pattern))
    else:
        files = list(input_dir.rglob(file_pattern)) if input_dir.is_dir() else []
    print(f"\nFound {len(files)} files to evaluate")

    if not files:
        print("No files found!")
        return

    # Process each file
    results = []
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing: {file_path.relative_to(input_dir)}")

        # Parse path information
        path_info = parser_func(file_path)
        prompt_type = path_info.get("prompt_type", "unknown")

        # Evaluate file
        metrics = evaluate_file(file_path, prompt_type)

        if metrics:
            # Build result row
            normalized_prompt = normalize_prompt_type(prompt_type)
            row = {
                "Dataset": path_info.get("dataset", "unknown"),
                "Prompt_Type": normalized_prompt,
                "Model": path_info.get("model", "unknown"),
                "File_Path": str(file_path),
            }

            # Add cross-dataset fields if present
            if path_info.get("source_dataset"):
                row["Source_Dataset"] = path_info["source_dataset"]
                row["Target_Dataset"] = path_info.get("target_dataset", "unknown")

            # Add question metrics
            row.update({
                "Question_Rouge-1": metrics.get("question_rouge1", 0),
                "Question_Rouge-2": metrics.get("question_rouge2", 0),
                "Question_RougeL": metrics.get("question_rougeL", 0),
                "Question_BertScore": metrics.get("question_bert_score_f1", 0),
                "Question_BLEU": metrics.get("question_bleu", 0),
                "Question_METEOR": metrics.get("question_meteor", 0),
            })

            # Add answer metrics if available
            if normalized_prompt == "generate_qa_pair":
                row.update({
                    "Answer_Rouge-1": metrics.get("answer_rouge1", 0),
                    "Answer_Rouge-2": metrics.get("answer_rouge2", 0),
                    "Answer_RougeL": metrics.get("answer_rougeL", 0),
                    "Answer_BertScore": metrics.get("answer_bert_score_f1", 0),
                    "Answer_BLEU": metrics.get("answer_bleu", 0),
                    "Answer_METEOR": metrics.get("answer_meteor", 0),
                })

            results.append(row)

            # Print summary
            print(f"  Dataset: {row['Dataset']}")
            print(f"  Model: {row['Model']}")
            print(f"  Prompt: {prompt_type} -> {normalized_prompt}")
            print(f"  BLEU: {metrics.get('question_bleu', 0):.4f}")
            print(f"  METEOR: {metrics.get('question_meteor', 0):.4f}")

    # Save results
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(['Dataset', 'Prompt_Type', 'Model'])

        # Create output directory if needed
        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        df.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to: {output_file}")

        # Print summary statistics
        print("\n=== Summary Statistics ===")

        # Group by dataset
        print("\nMean scores by dataset:")
        metric_cols = [col for col in df.columns if any(m in col for m in ['Rouge', 'BLEU', 'METEOR', 'BertScore'])]
        if metric_cols:
            summary = df.groupby('Dataset')[metric_cols].mean()
            print(summary.round(4))

        # Group by model
        print("\nMean scores by model:")
        if metric_cols:
            summary = df.groupby('Model')[metric_cols].mean()
            print(summary.round(4))
    else:
        print("\nNo results to save.")


if __name__ == "__main__":
    main()