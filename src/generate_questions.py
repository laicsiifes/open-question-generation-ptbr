import argparse
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

from config import get_bnb_config, get_generation_config
from models_utils import convert_to_chat_template, extract_assistant_response

def parse_args():
    parser = argparse.ArgumentParser(description="Generate questions using a fine-tuned model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the fine-tuned model or model name on Hugging Face Hub"
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Path to the tokenizer (if different from model path)"
    )
    parser.add_argument(
        "--context",
        type=str,
        required=True,
        help="Context to generate a question for"
    )
    parser.add_argument(
        "--answer",
        type=str,
        default=None,
        help="Answer to use in context (if the model was trained with answer input)"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for generation"
    )
    parser.add_argument(
        "--use_answer",
        action="store_true",
        help="Whether to include the answer in the prompt"
    )
    parser.add_argument(
        "--generate_qa_pair",
        action="store_true",
        help="Whether to generate both question and answer (requires a model trained with generate_qa_pair mode)"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Initialize tokenizer
    tokenizer_path = args.tokenizer_path if args.tokenizer_path else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Configure quantization
    bnb_config = BitsAndBytesConfig(**get_bnb_config())
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    # Prepare prompt
    chat_data = convert_to_chat_template(
        args.context, 
        args.answer if args.use_answer else None,
        training=False,
        generate_answer=args.generate_qa_pair,
        tokenizer=tokenizer
    )
    prompt = chat_data["text"]
    
    # Tokenize input
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(device)
    
    # Configure generation parameters
    gen_config = get_generation_config(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature
    )
    gen_config["pad_token_id"] = tokenizer.eos_token_id
    
    # Generate output
    outputs = model.generate(
        **inputs,
        **gen_config
    )
    
    # Decode output
    generated_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract question and answer if needed
    if args.generate_qa_pair:
        generated_result = extract_assistant_response(generated_output, extract_qa_pair=True)
        generated_question = generated_result["question"]
        generated_answer = generated_result["answer"]
    else:
        generated_question = extract_assistant_response(generated_output)
        generated_answer = None
    
    # Print raw output for debugging
    print("\n" + "-" * 50)
    print("Raw Model Output (first 200 chars):")
    print(generated_output[:200] + "..." if len(generated_output) > 200 else generated_output)
    
    # Print results
    print("\n" + "-" * 50)
    print("Context:")
    print(args.context)
    if args.use_answer and args.answer:
        print("\nInput Answer:")
        print(args.answer)
    print("\nGenerated Question:")
    print(generated_question if generated_question else "No question generated")
    if args.generate_qa_pair and generated_answer:
        print("\nGenerated Answer:")
        print(generated_answer)
    print("-" * 50)

if __name__ == "__main__":
    main()