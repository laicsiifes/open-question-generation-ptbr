import os
import json
import argparse
import torch
import gc

from dotenv import load_dotenv
from huggingface_hub import login
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import PeftModel
from config import (
    TRAINING_CONFIG,
    get_generation_config,
    get_bnb_config
)
from models_utils import (
    convert_to_chat_template,
    extract_assistant_response,
    get_data_from_ds
)


outputs_dir = "../data/outputs/finetuned"
prompt_dir = "../data/prompts"

os.makedirs(name=outputs_dir, exist_ok=True)

# pip install -r requirements.txt
# pip install -U bitsandbytes
# python3 run_eval_models_peft.py --base_model_path meta-llama/Llama-3.1-8B-Instruct --adapter_path tiagofvb/llama3.1_8b_instruct_pira_context_and_answer_ep8_medium --model_name llama3.1_8b_pira_context_and_answer --batch_size 5
def parse_args():

    parser = argparse.ArgumentParser(description="Evaluate a PEFT fine-tuned model for question generation")

    config = {
        "base_model_path": "meta-llama/Llama-3.1-8B-Instruct",
        "adapter_path": None,  # Must be provided
        "tokenizer_path": None,
        "model_name": "llama_31_8B_finetuned_pira",
        "batch_size": 20,
        "max_new_tokens": 128,
        "use_quantization": True,
        "machine_size": "medium"
    }

    parser.add_argument(
        "--base_model_path",
        type=str,
        required=False,
        default=config["base_model_path"],
        help="Path to the base model on Hugging Face Hub (e.g., meta-llama/Llama-3.1-8B-Instruct)"
    )

    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the PEFT adapter directory (e.g., ../data/outputs/llms/squad2-pt-br-no-impossible-questions/context_only/llama3.1-8b-instruct-ep1-final)"
    )

    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Path to the tokenizer (if different from base model path)"
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The dataset to evaluate on. If not specified, all datasets will be evaluated."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default=config["model_name"],
        help="Model name for output file naming"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=config["batch_size"],
        help="Batch size for evaluation"
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=config["max_new_tokens"],
        help="Maximum number of new tokens to generate"
    )

    parser.add_argument(
        "--use_quantization",
        action="store_true",
        default=False,
        help="Use 4-bit quantization for memory efficiency"
    )

    parser.add_argument(
        "--machine_size",
        type=str,
        default=config["machine_size"],
        choices=["small", "medium", "large"],
        help="Machine size for quantization config (small: 8GB VRAM, medium: 16GB, large: 24GB+)"
    )

    return parser.parse_args()

def generate_questions(model, tokenizer, contexts, answers, prompt_template,
                       max_length=2560, max_new_tokens=128, use_answer=False, device="cuda"):
    """Generate questions using the model"""

    prompts = [
        convert_to_chat_template(
            context=context,
            prompt_template=prompt_template,
            answer=answer if use_answer else None,
            training=False,
            tokenizer=tokenizer
        )["text"]
        for context, answer in zip(contexts, answers)
    ]

    # Get the actual device the model is on
    model_device = next(model.parameters()).device

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length
    ).to(model_device)

    # Configure generation parameters
    gen_config = get_generation_config(max_new_tokens=max_new_tokens)
    gen_config["pad_token_id"] = tokenizer.eos_token_id

    # Generate outputs
    outputs = model.generate(
        **inputs,
        **gen_config
    )

    # Decode only the newly generated tokens (exclude the input prompt)
    input_length = inputs.input_ids.shape[1]
    new_tokens = outputs[:, input_length:]
    generated_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    return generated_texts

def evaluate_single_mode(args, train_mode, model, tokenizer, dataset, device):
    """Evaluate model for a single training mode"""

    # Training configuration
    training_config = TRAINING_CONFIG[train_mode]
    use_answer = training_config["feed_context_answer_in_prompt"]
    is_generate_answer = training_config["generate_answer"]

    # Adjust max_new_tokens for generate_qa_pair mode
    max_new_tokens = 256 if is_generate_answer else args.max_new_tokens

    # Load prompt template
    prompt_path = os.path.join(prompt_dir, f'{train_mode}.txt')
    with open(file=prompt_path, mode='r', encoding='UTF-8') as file:
        prompt_template = file.read()

    # Extract data from dataset
    data = dataset.map(get_data_from_ds, with_indices=True, batched=False)

    # Prepare output file path
    output_file = os.path.join(
        outputs_dir,
        args.dataset_name.split("/")[-1],
        train_mode,
        f'{args.model_name}_predictions.json'
    )

    # Load existing results if any
    all_results = []
    examples_processed = set()

    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            try:
                all_results = json.load(f)
                examples_processed = set([r["reference_question"] for r in all_results])
            except json.JSONDecodeError:
                pass

    print(f"\nEvaluating mode: {train_mode}")
    print(f"Output file: {output_file}")

    # Generate questions in batches
    for i in range(0, len(data), args.batch_size):
        batch = data[i:i+args.batch_size]
        contexts = batch["context"]
        reference_questions = batch["reference_question"]
        answers = batch["reference_answer"]

        # Skip if all examples in batch are already processed
        ref_processed = [1 if ref in examples_processed else 0 for ref in reference_questions]
        if sum(ref_processed) == len(reference_questions):
            continue

        generated_outputs = generate_questions(
            model,
            tokenizer,
            contexts,
            answers,
            prompt_template,
            max_new_tokens=max_new_tokens,
            use_answer=use_answer,
            device=device
        )

        # Extract assistant responses
        generated_questions = extract_assistant_response(generated_outputs, extract_qa_pair=is_generate_answer)

        # Create result entries
        for j, (ctx, ref_q, ref_a, gen_q, gen_out) in enumerate(zip(
            contexts,
            batch["reference_question"],
            answers,
            generated_questions,
            generated_outputs
        )):
            idx = i + j
            result = {
                "id": batch["id"][j] if "id" in batch else idx,
                "context": ctx,
                "reference_question": ref_q,
                "reference_answer": ref_a,
                "generated_prediction": gen_out,
                "generated_question": gen_q["question"],
                "generated_answer": gen_q["answer"] if "answer" in gen_q else None
            }
            all_results.append(result)

        # Print progress
        print(f"  Processed {min(i + args.batch_size, len(data))}/{len(data)} examples")

        # Save results to file
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=4, ensure_ascii=False)

    print(f"  Results saved to {output_file}")
    return all_results


def main():
    args = parse_args()

    # Get available datasets
    available_datasets = [
        "paulopirozelli/pira",
        "benjleite/FairytaleQA-translated-ptBR",
        "tiagofvb/squad2-pt-br-no-impossible-questions"
    ]

    # Determine which datasets to evaluate
    if args.dataset_name:
        datasets_to_evaluate = [args.dataset_name]
    else:
        datasets_to_evaluate = available_datasets

    # Initialize tokenizer
    tokenizer_path = args.tokenizer_path if args.tokenizer_path else args.base_model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Base model: {args.base_model_path}")
    print(f"Adapter path: {args.adapter_path}")
    print(f"Quantization: {args.use_quantization}")

    # Load base model with optional quantization
    if args.use_quantization and device == "cuda":
        print(f"Loading with {args.machine_size} machine quantization config")
        bnb_config = BitsAndBytesConfig(**get_bnb_config(args.machine_size))
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16
        )
    else:
        print("Loading without quantization")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            device_map="auto",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )

    # Load PEFT adapter
    print("Loading PEFT adapter...")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    print("PEFT adapter loaded successfully")

    # Define train modes to evaluate
    train_modes = ["context_only", "generate_qa_pair", "context_and_answer"]

    print(f"\nStarting evaluation...")
    print(f"Datasets: {datasets_to_evaluate}")
    print(f"Train modes: {train_modes}")

    # Evaluate for each dataset and train mode
    all_results = {}
    for dataset_name in datasets_to_evaluate:
        print(f"\n{'='*60}")
        print(f"Evaluating dataset: {dataset_name}")
        print(f"{'='*60}")

        # Load dataset
        dataset = load_dataset(dataset_name, split="test")

        # Create a temporary args object with the current dataset
        dataset_args = argparse.Namespace(**vars(args))
        dataset_args.dataset_name = dataset_name

        # Evaluate for each train mode
        dataset_results = {}
        for train_mode in train_modes:
            results = evaluate_single_mode(dataset_args, train_mode, model, tokenizer, dataset, device)
            dataset_results[train_mode] = results

        all_results[dataset_name] = dataset_results

        # Clear memory between datasets
        del dataset
        del dataset_results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print(f"\nMemory cleared after {dataset_name}")

    print(f"\nEvaluation completed for all datasets and modes!")


if __name__ == "__main__":

    load_dotenv()

    HF_TOKEN = os.getenv('HF_TOKEN')

    login(token=HF_TOKEN)

    main()
