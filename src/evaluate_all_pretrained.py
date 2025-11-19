#!/usr/bin/env python
"""
Legacy evaluation script - redirects to the new simplified version.
This file is kept for backward compatibility.

For new usage, please use: evaluate_with_presets.py
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def main():
    """Redirect to new evaluation script with appropriate preset"""
    print("\n" + "="*60)
    print("NOTICE: This script is deprecated!")
    print("Please use the new simplified script: evaluate_with_presets.py")
    print("="*60 + "\n")

    # Import the new script
    from evaluate_with_presets import main as new_main

    # Detect which preset to use based on arguments
    args = sys.argv[1:]

    # Map old arguments to new presets
    if "--input_dir" in args:
        idx = args.index("--input_dir") + 1
        if idx < len(args):
            input_dir = args[idx]
            if "llms" in input_dir:
                print("Detected LLMs directory - using 'llms' preset")
                sys.argv = ["evaluate_with_presets.py", "--preset", "llms"]
            elif "ptt5" in input_dir:
                print("Detected PTT5 directory - using 'ptt5' preset")
                sys.argv = ["evaluate_with_presets.py", "--preset", "ptt5"]
            elif "cross" in input_dir:
                print("Detected cross-dataset directory - using 'cross_dataset' preset")
                sys.argv = ["evaluate_with_presets.py", "--preset", "cross_dataset"]
            else:
                print("Using 'pretrained' preset as default")
                sys.argv = ["evaluate_with_presets.py", "--preset", "pretrained"]
    else:
        # Default to pretrained
        print("No input directory specified - using 'pretrained' preset")
        sys.argv = ["evaluate_with_presets.py", "--preset", "pretrained"]

    # Add any output file override
    if "--output_file" in args:
        idx = args.index("--output_file") + 1
        if idx < len(args):
            sys.argv.extend(["--output_file", args[idx]])

    print(f"Running: python {' '.join(sys.argv)}\n")

    # Run the new script
    new_main()


# Keep these functions for backward compatibility with test scripts
def normalize_prompt_type(prompt_type: str) -> str:
    """Normalize prompt type names to consistent format"""
    mapping = {
        "in_ctx_ans_out_question": "context_and_answer",
        "in_ctx_out_question": "context_only",
        "in_ctx_out_question_answer": "generate_qa_pair",
        "context_and_answer": "context_and_answer",
        "context_only": "context_only",
        "generate_qa_pair": "generate_qa_pair"
    }
    return mapping.get(prompt_type, prompt_type)


def evaluate_single_file(file_path, prompt_type):
    """Evaluate a single file - kept for backward compatibility"""
    from evaluate_with_presets import evaluate_file
    from pathlib import Path
    return evaluate_file(Path(file_path), prompt_type)


def extract_info_from_path(file_path, eval_type="auto"):
    """Extract metadata from file path - kept for backward compatibility"""
    from pathlib import Path
    from evaluate_with_presets import (
        parse_llms_path, parse_pretrained_path,
        parse_ptt5_path, parse_cross_dataset_path
    )

    path = Path(file_path)
    parts = path.parts

    # Auto-detect evaluation type if needed
    if eval_type == "auto":
        if "llms" in parts:
            eval_type = "llms"
        elif "pretrained" in parts:
            eval_type = "pretrained"
        elif "ptt5" in parts:
            eval_type = "ptt5"
        elif "cross_dataset" in parts or "cross_evaluation_results" in parts:
            eval_type = "cross_dataset"
        else:
            eval_type = "pretrained"

    # Use appropriate parser
    if eval_type == "llms":
        info = parse_llms_path(path)
    elif eval_type == "ptt5":
        info = parse_ptt5_path(path)
    elif eval_type == "cross_dataset":
        info = parse_cross_dataset_path(path)
    else:
        info = parse_pretrained_path(path)

    # Return in old format (tuple)
    return (
        info.get("dataset", "unknown"),
        info.get("prompt_type", "unknown"),
        info.get("model", "unknown"),
        info.get("source_dataset"),
        info.get("target_dataset")
    )


if __name__ == "__main__":
    main()
