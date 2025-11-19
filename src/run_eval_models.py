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
    # BitsAndBytesConfig
)
from config import (
    TRAINING_CONFIG,
    get_generation_config
)
from models_utils import (
    convert_to_chat_template,
    extract_assistant_response,
    get_data_from_ds
)


outputs_dir = "../data/outputs/pretrained"
prompt_dir = "../data/prompts"

os.makedirs(name=outputs_dir, exist_ok=True)


def parse_args():

    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned model for question generation")

    config = {

        "tokenizer_path": None,

        # "model_name": "llama_32_1B",
        # "model_path": "unsloth/Llama-3.2-1B-Instruct",

        # "model_name": "llama_32_3B",
        # "model_path": "unsloth/Llama-3.2-3B-Instruct",

        # "model_name": "llama_31_8B",
        # "model_path": "meta-llama/Llama-3.1-8B-Instruct",

        # "model_name": "tucano_1b",
        # "model_path": "TucanoBR/Tucano-1b1-Instruct",

        # "model_name": "tucano_2b",
        # "model_path": "TucanoBR/Tucano-2b4-Instruct",


        # "model_name": "qwen3_0.6b",
        # "model_path": "Qwen/Qwen3-0.6B-Base",

        # "model_name": "qwen3_8b",
        # "model_path": "Qwen/Qwen3-8B-Base",

        "model_name": "qwen3_4b",
        "model_path": "Qwen/Qwen3-4B-Base",

        "batch_size": 20,

        "max_new_tokens": 128,

    }

    parser.add_argument(
        "--model_path",
        type=str,
        required=False,
        default=config["model_path"],
        help="Path to the fine-tuned model or model name on Hugging Face Hub"
    )

    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Path to the tokenizer (if different from model path)"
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
    
    # Print a sample of generated text for debugging
    # if len(generated_texts) > 0:
    #     print("\nSample generated text:")
    #     print(generated_texts[0][:200] + "...\n")
    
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
    
    # Get available datasets from parse_args
    available_datasets = [
        "paulopirozelli/pira",
        "benjleite/FairytaleQA-translated-ptBR",
        "tiagofvb/squad2-pt-br-no-impossible-questions"
    ]
    
    # Determine which datasets to evaluate
    if args.dataset_name:
        # Single dataset specified
        datasets_to_evaluate = [args.dataset_name]
    else:
        # No dataset specified, evaluate all
        datasets_to_evaluate = available_datasets
    
    # Initialize tokenizer
    tokenizer_path = args.tokenizer_path if args.tokenizer_path else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    # Configure quantization
    # bnb_config = BitsAndBytesConfig(**get_bnb_config())
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Try loading with different strategies based on model type
    try:
        # First try without device_map for models with adapters
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            # quantization_config=bnb_config,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        model = model.to(device)
    except Exception as e:
        print(f"Initial loading failed: {e}")
        print("Trying with device_map='auto'...")
        # Fallback to device_map for regular models
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            # quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
    
    # Define train modes to evaluate
    train_modes = ["context_only", "context_and_answer", "generate_qa_pair"]
    
    print(f"\nStarting evaluation...")
    print(f"Model: {args.model_path}")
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
