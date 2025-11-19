import os
import gc
import argparse
from typing import List, Optional, Dict, Any
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from trl import SFTTrainer
from pydantic import BaseModel, Field, validator
import torch

from config import (
    MODEL_CONFIG,
    TRAINING_CONFIG,
    LORA_CONFIG_PRESETS,
    get_bnb_config,
    get_training_args
)
from models_utils import (
    process_dataset,
    convert_to_chat_template,
    compute_metrics,
    preprocess_logits_for_metrics,
    get_data_from_ds,
    PROMPTS
)


def clear_gpu_memory():
    """Clear GPU memory between training sessions."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()
    print("🧹 GPU memory cleared")


class TrainingArgs(BaseModel):
    """Pydantic model for training arguments validation."""
    model_name: str = Field(default="llama3.1-8b-instruct", description="The model to fine-tune")
    train_modes: List[str] = Field(default_factory=lambda: list(TRAINING_CONFIG.keys()), description="The training modes to use")
    num_epochs: int = Field(default=1, ge=1, description="Number of training epochs")
    batch_size: int = Field(default=4, ge=1, description="Training batch size")
    dataset_names: List[str] = Field(default_factory=lambda: [
        "paulopirozelli/pira",
        "benjleite/FairytaleQA-translated-ptBR",
        "tiagofvb/squad2-pt-br-no-impossible-questions"
    ], description="The datasets to use for fine-tuning")
    output_dir: Optional[str] = Field(default=None, description="Directory to save the model to")
    machine_size: str = Field(default="medium", description="Machine size for optimization")
    skip_hub: bool = Field(default=False, description="Skip uploading to Hugging Face Hub")
    hub_model_id: Optional[str] = Field(default=None, description="Model ID for Hugging Face Hub")
    hf_api_key: Optional[str] = Field(default=None, description="Hugging Face API key")
    use_metrics: bool = Field(default=False, description="Enable computation of metrics during training")

    @validator('model_name')
    def validate_model_name(cls, v: str) -> str:
        if v not in MODEL_CONFIG:
            raise ValueError(f"Model {v} not supported. Available models: {list(MODEL_CONFIG.keys())}")
        return v

    @validator('train_modes')
    def validate_train_modes(cls, v: List[str]) -> List[str]:
        available_modes = set(TRAINING_CONFIG.keys())
        invalid_modes = [mode for mode in v if mode not in available_modes]
        if invalid_modes:
            raise ValueError(f"Invalid training modes: {invalid_modes}. Available modes: {list(available_modes)}")
        if not v:
            raise ValueError("At least one training mode must be specified")
        return v

    @validator('machine_size')
    def validate_machine_size(cls, v: str) -> str:
        if v not in ["small", "medium", "large"]:
            raise ValueError(f"Machine size {v} not supported. Available sizes: small, medium, large")
        return v


def parse_args() -> TrainingArgs:
    """Parse command line arguments and return validated TrainingArgs."""
    parser = argparse.ArgumentParser(description="Fine-tune a language model for question generation")
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama3.1-8b-instruct",
        choices=list(MODEL_CONFIG.keys()),
        help="The model to fine-tune"
    )
    parser.add_argument(
        "--train_modes",
        type=str,
        nargs='+',
        default=list(TRAINING_CONFIG.keys()),
        choices=list(TRAINING_CONFIG.keys()),
        help="The training configurations to use (can specify multiple)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=1,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--dataset_names",
        type=str,
        nargs='+',
        default=[
            "paulopirozelli/pira",
            "benjleite/FairytaleQA-translated-ptBR",
            "tiagofvb/squad2-pt-br-no-impossible-questions"
        ],
        help="The datasets to use for fine-tuning (can specify multiple)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save the model to (overrides default)"
    )
    parser.add_argument(
        "--machine_size",
        type=str,
        default="medium",
        choices=["small", "medium", "large"],
        help="Machine size to optimize LoRA configuration (small: 8GB VRAM, medium: 16GB, large: 24GB+)"
    )
    parser.add_argument(
        "--skip_hub",
        action="store_true",
        help="Skip uploading the model to Hugging Face Hub"
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="Model ID for uploading to Hugging Face Hub (default: {username}/{model_name}_{train_mode})"
    )
    parser.add_argument("--hf-api-key", type=str, default=None, help="Hugging Face API key")
    parser.add_argument("--use-metrics", action="store_true", help="Enable computation of metrics during training")

    args = parser.parse_args()

    # Convert argparse namespace to dict and create validated TrainingArgs
    args_dict = {
        'model_name': args.model_name,
        'train_modes': args.train_modes,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'dataset_names': args.dataset_names,
        'output_dir': args.output_dir,
        'machine_size': args.machine_size,
        'skip_hub': args.skip_hub,
        'hub_model_id': args.hub_model_id,
        'hf_api_key': getattr(args, 'hf_api_key', None),
        'use_metrics': getattr(args, 'use_metrics', False)
    }

    return TrainingArgs(**args_dict)


def _setup_output_directory(args: TrainingArgs, train_mode: str, dataset_name: str) -> str:
    """Setup output directory for training mode and dataset."""
    training_config = TRAINING_CONFIG[train_mode]
    output_dir = args.output_dir if args.output_dir else training_config["output_dir"]
    dataset_short_name = dataset_name.split("/")[-1]
    output_dir = os.path.join(output_dir, dataset_short_name, train_mode)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _load_and_prepare_model(args: TrainingArgs, model_config: Dict[str, Any]) -> AutoModelForCausalLM:
    """Load and prepare model with quantization and LoRA."""
    # Configure quantization
    bnb_config = BitsAndBytesConfig(**get_bnb_config(args.machine_size))
    print(f"Using {args.machine_size} machine quantization")

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_config["model_id"],
        quantization_config=bnb_config,
        device_map="auto"
    )

    # Setup for training
    if args.machine_size == "small":
        model.gradient_checkpointing_enable()

    model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_params = LORA_CONFIG_PRESETS[args.machine_size]
    lora_config = LoraConfig(
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        target_modules=model_config["target_modules"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
        task_type=lora_params["task_type"]
    )

    return get_peft_model(model, lora_config)


def _prepare_datasets(args: TrainingArgs, train_mode: str, dataset: Any, tokenizer: AutoTokenizer) -> tuple:
    """Prepare training and validation datasets."""
    training_config = TRAINING_CONFIG[train_mode]
    generate_answer = training_config["generate_answer"]
    feed_context_answer = training_config["feed_context_answer_in_prompt"]

    # Get the appropriate prompt template
    if feed_context_answer:
        prompt_template = PROMPTS.get("context_and_answer", "")
    elif generate_answer:
        prompt_template = PROMPTS.get("generate_qa_pair", "")
    else:
        prompt_template = PROMPTS.get("context_only", "")

    # First normalize the dataset columns using get_data_from_ds
    normalized_train = dataset['train'].map(get_data_from_ds, with_indices=True, batched=False)
    normalized_val = dataset['validation'].map(get_data_from_ds, with_indices=True, batched=False)

    # Chat template processing with normalized data
    def process_fn(x):
        # Now we can use the normalized column names
        answer = x.get('reference_answer') if feed_context_answer else None
        question = x.get('reference_question')

        return convert_to_chat_template(
            context=x['context'],
            prompt_template=prompt_template,
            answer=answer,
            question=question,
            generate_answer=generate_answer,
            training=True,
            tokenizer=tokenizer
        )

    tokenized_train = normalized_train.map(process_fn, remove_columns=normalized_train.column_names)
    tokenized_val = normalized_val.map(process_fn, remove_columns=normalized_val.column_names)
    return tokenized_train, tokenized_val


def _create_trainer(args: TrainingArgs, train_mode: str, model: AutoModelForCausalLM,
                   tokenized_train: Any, tokenized_val: Any, tokenizer: AutoTokenizer,
                   output_dir: str) -> SFTTrainer:
    """Create and configure the trainer."""
    training_config = TRAINING_CONFIG[train_mode]

    if args.use_metrics:
        training_config["use_metrics"] = True

    training_args = TrainingArguments(
        **get_training_args(
            output_dir=output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            machine_size=args.machine_size
        )
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_val,
        "data_collator": data_collator,
    }

    if training_config.get("use_metrics", False):
        trainer_kwargs["compute_metrics"] = lambda eval_preds: compute_metrics(eval_preds, tokenizer)
        trainer_kwargs["preprocess_logits_for_metrics"] = preprocess_logits_for_metrics

    return SFTTrainer(**trainer_kwargs)


def _save_and_push_model(args: TrainingArgs, train_mode: str, dataset_name: str, trainer: SFTTrainer,
                        tokenizer: AutoTokenizer, output_dir: str) -> str:
    """Save model locally and optionally push to hub."""
    # Include epochs in the final output directory name
    final_output_dir = os.path.join(output_dir, f"{args.model_name}-ep{args.num_epochs}-final")
    trainer.save_model(final_output_dir)
    print(f"Model saved to {final_output_dir}")

    if not args.skip_hub:
        try:
            dataset_short_name = dataset_name.split("/")[-1]

            if args.hub_model_id:
                # Add dataset, mode, and epochs to custom hub_model_id
                model_id = f"{args.hub_model_id}_{dataset_short_name}_{train_mode}_ep{args.num_epochs}"
            else:
                # Format: modelname_dataset_mode_epX_machinesize
                model_id = f"{args.model_name.replace('-', '_')}_{dataset_short_name}_{train_mode}_ep{args.num_epochs}_{args.machine_size}"

            # Create model description with training details
            description = f"Fine-tuned {args.model_name} on {dataset_name} dataset using {train_mode} mode. Epochs: {args.num_epochs}, Machine: {args.machine_size}"

            print(f"Pushing to hub as {model_id}...")
            trainer.model.push_to_hub(model_id, private=True, repo_description=description)
            tokenizer.save_pretrained(final_output_dir)
            tokenizer.push_to_hub(model_id, private=True)
            print(f"✅ Pushed to hub: {model_id}")
        except Exception as e:
            print(f"❌ Hub push failed: {e}")

    return final_output_dir


def train_single_mode(args: TrainingArgs, train_mode: str, dataset_name: str, model_config: Dict[str, Any],
                     dataset: Any, tokenizer: AutoTokenizer) -> str:
    """Train a model for a single training mode and dataset."""
    print(f"\n{'='*60}")
    print(f"Starting training for mode: {train_mode}, dataset: {dataset_name}")
    print(f"{'='*60}")

    # Clear memory before loading new model
    clear_gpu_memory()

    output_dir = _setup_output_directory(args, train_mode, dataset_name)
    model = _load_and_prepare_model(args, model_config)
    tokenized_train, tokenized_val = _prepare_datasets(args, train_mode, dataset, tokenizer)
    trainer = _create_trainer(args, train_mode, model, tokenized_train, tokenized_val, tokenizer, output_dir)

    trainer.train()

    # Save model before clearing memory
    final_model_path = _save_and_push_model(args, train_mode, dataset_name, trainer, tokenizer, output_dir)

    # Clear memory after training
    del trainer
    del model
    clear_gpu_memory()

    return final_model_path

# might need to use
# pip install --upgrade bitsandbytes
# pip3 install torch torchvision
# python3 src/run_fine_tuning.py --num_epochs 1  --hf-api-key
def main():
    args = parse_args()
    if not args.hf_api_key:
        raise Exception("Please provide your Hugging Face API key using the --hf-api-key argument")
    os.environ["HF_TOKEN"] = args.hf_api_key

    print(f"Starting multi-mode, multi-dataset training:")
    print(f"Datasets ({len(args.dataset_names)}): {', '.join(args.dataset_names)}")
    print(f"Modes ({len(args.train_modes)}): {', '.join(args.train_modes)}")
    print(f"Model: {args.model_name}")
    print(f"Machine size: {args.machine_size}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Total training runs: {len(args.dataset_names) * len(args.train_modes)}")
    print()

    # Clear initial GPU memory
    clear_gpu_memory()

    # Get model configuration (shared across all training modes)
    model_config = MODEL_CONFIG[args.model_name]

    # Initialize tokenizer (shared across all training modes)
    tokenizer = AutoTokenizer.from_pretrained(model_config["tokenizer_id"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Set chat template if not already set (common issue with Llama models)
    if tokenizer.chat_template is None:
        # Llama 3.1 chat template
        tokenizer.chat_template = """{{- bos_token }}
{%- if custom_tools is defined %}
    {%- set tools = custom_tools %}
{%- endif %}
{%- if not tools_in_user_message is defined %}
    {%- set tools_in_user_message = true %}
{%- endif %}
{%- if not date_string is defined %}
    {%- if strftime_now is defined %}
        {%- set date_string = strftime_now("%d %b %Y") %}
    {%- else %}
        {%- set date_string = "26 Jul 2024" %}
    {%- endif %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}

{#- This block extracts the system message, so we can slot it into the right place. #}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
{%- endif %}

{#- System message #}
{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}
{%- if tools is not none %}
    {{- "Environment: ipython\\n" }}
{%- endif %}
{{- "Cutting Knowledge Date: December 2023\\n" }}
{{- "Today Date: " + date_string + "\\n\\n" }}
{%- if tools is not none and not tools_in_user_message %}
    {{- "You have access to the following functions. To call a function, please respond with JSON for a function call." }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\\n\\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\\n\\n" }}
    {%- endfor %}
{%- endif %}
{{- system_message }}
{{- "<|eot_id|>" }}

{#- Custom tools are passed in a user message with some extra guidance #}
{%- if tools_in_user_message and not tools is none %}
    {#- Extract the first user message so we can plug it in here #}
    {%- if messages | length != 0 %}
        {%- set first_user_message = messages[0]['content']|trim %}
        {%- set messages = messages[1:] %}
    {%- else %}
        {{- raise_exception("Cannot put tools in the first user message when there's no first user message!") }}
{%- endif %}
    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}
    {{- "Given the following functions, please respond with a JSON for a function call " }}
    {{- "with its proper arguments that best answers the given prompt.\\n\\n" }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\\n\\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\\n\\n" }}
    {%- endfor %}
    {{- first_user_message + "<|eot_id|>"}}
{%- endif %}

{%- for message in messages %}
    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}
    {%- elif 'tool_calls' in message %}
        {%- if not message.tool_calls|length == 1 %}
            {{- raise_exception("This model only supports single tool-calls at once!") }}
        {%- endif %}
        {%- set tool_call = message.tool_calls[0].function %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}
        {{- '{"name": "' + tool_call.name + '", ' }}
        {{- '"parameters": ' }}
        {{- tool_call.arguments | tojson }}
        {{- "}" }}
        {{- "<|eot_id|>" }}
    {%- elif message.role == "tool" or message.role == "ipython" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\\n\\n" }}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}
{%- endif %}"""

    # Track trained models and progress
    trained_models: List[str] = []
    training_results: Dict[str, str] = {}

    # Initialize all combinations as pending
    all_combinations = [(d, m) for d in args.dataset_names for m in args.train_modes]
    pending_combinations = set(all_combinations)
    completed_combinations = set()
    failed_combinations = set()

    # Train model for each dataset and training mode combination
    total_runs = len(all_combinations)
    run_count = 0

    print(f"\n📋 Training Plan:")
    print(f"{'='*80}")
    for i, (dataset, mode) in enumerate(all_combinations, 1):
        print(f"{i:2d}. {dataset.split('/')[-1]:40s} → {mode:20s}")
    print(f"{'='*80}\n")

    for dataset_name in args.dataset_names:
        print(f"\n{'='*100}")
        print(f"Loading dataset: {dataset_name}")
        print(f"{'='*100}")

        try:
            dataset = load_dataset(dataset_name)
            print(f"Dataset loaded successfully. Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}, Test: {len(dataset['test'])}")
        except Exception as e:
            print(f"❌ Failed to load dataset {dataset_name}: {e}")
            # Mark all modes for this dataset as failed
            for train_mode in args.train_modes:
                run_count += 1
                key = f"{dataset_name}:{train_mode}"
                training_results[key] = f"❌ Dataset load failed - {str(e)}"
                combination = (dataset_name, train_mode)
                pending_combinations.discard(combination)
                failed_combinations.add(combination)
            continue

        for train_mode in args.train_modes:
            run_count += 1
            key = f"{dataset_name}:{train_mode}"
            combination = (dataset_name, train_mode)

            print(f"\n{'='*80}")
            print(f"📊 Progress: {run_count}/{total_runs} (Completed: {len(completed_combinations)}, Failed: {len(failed_combinations)}, Pending: {len(pending_combinations)})")
            print(f"🚀 Training: {dataset_name.split('/')[-1]} → {train_mode}")
            print(f"{'='*80}")

            try:
                final_model_path = train_single_mode(
                    args=args,
                    train_mode=train_mode,
                    dataset_name=dataset_name,
                    model_config=model_config,
                    dataset=dataset,
                    tokenizer=tokenizer
                )
                trained_models.append(final_model_path)
                training_results[key] = "✅ Success"
                pending_combinations.discard(combination)
                completed_combinations.add(combination)
                print(f"\n✅ Successfully completed: {dataset_name.split('/')[-1]} → {train_mode}")

            except Exception as e:
                error_msg = f"❌ Failed - {str(e)}"
                training_results[key] = error_msg
                pending_combinations.discard(combination)
                failed_combinations.add(combination)
                print(f"\n❌ Error training {dataset_name.split('/')[-1]} → {train_mode}: {e}")
                print("Continuing with next training configuration...")
                # Clear memory after error to prevent accumulation
                clear_gpu_memory()
                continue

            # Show remaining combinations if any
            if pending_combinations and run_count % 3 == 0:  # Show every 3 runs
                print(f"\n📝 Remaining combinations ({len(pending_combinations)}):")
                for i, (d, m) in enumerate(sorted(pending_combinations)[:5], 1):  # Show max 5
                    print(f"   {i}. {d.split('/')[-1]:30s} → {m}")
                if len(pending_combinations) > 5:
                    print(f"   ... and {len(pending_combinations) - 5} more")

    # Print final summary
    print(f"\n{'='*100}")
    print("📊 FINAL TRAINING SUMMARY")
    print(f"{'='*100}")
    print(f"Model: {args.model_name}")
    print(f"Machine size: {args.machine_size}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print()

    # Status Overview
    print(f"📈 Training Statistics:")
    print(f"   Total combinations planned: {total_runs}")
    print(f"   ✅ Completed successfully: {len(completed_combinations)}")
    print(f"   ❌ Failed: {len(failed_combinations)}")
    print(f"   ⏳ Pending/Skipped: {len(pending_combinations)}")
    print()

    # Detailed breakdown by dataset
    print(f"📋 Breakdown by Dataset:")
    for dataset_name in args.dataset_names:
        dataset_short = dataset_name.split('/')[-1]
        dataset_results = {mode: training_results.get(f"{dataset_name}:{mode}", "⏳ Not attempted")
                          for mode in args.train_modes}

        success_count = sum(1 for r in dataset_results.values() if "✅" in r)
        fail_count = sum(1 for r in dataset_results.values() if "❌" in r)

        print(f"\n   {dataset_short}:")
        print(f"      Status: {success_count}/{len(args.train_modes)} completed")
        for mode, result in dataset_results.items():
            status_icon = "✅" if "✅" in result else ("❌" if "❌" in result else "⏳")
            print(f"      {status_icon} {mode:25s}: {result[:50]}")

    # Show failed combinations explicitly
    if failed_combinations:
        print(f"\n❌ Failed Combinations ({len(failed_combinations)}):")
        for dataset, mode in sorted(failed_combinations):
            key = f"{dataset}:{mode}"
            reason = training_results.get(key, "Unknown error")
            print(f"   • {dataset.split('/')[-1]:30s} → {mode:20s}: {reason[:50]}")

    # Show pending combinations if any
    if pending_combinations:
        print(f"\n⏳ Pending Combinations ({len(pending_combinations)}):")
        for dataset, mode in sorted(pending_combinations):
            print(f"   • {dataset.split('/')[-1]:30s} → {mode}")

    # Model paths
    if trained_models:
        print(f"\n💾 Trained models saved to:")
        for i, model_path in enumerate(trained_models, 1):
            print(f"   {i:2d}. {model_path}")

    print(f"\n{'='*100}")

    # Final status message
    if len(completed_combinations) == total_runs:
        print("🎉 All training combinations completed successfully!")
    elif completed_combinations:
        success_rate = (len(completed_combinations) / total_runs) * 100
        print(f"⚠️  Partial success: {len(completed_combinations)}/{total_runs} combinations completed ({success_rate:.1f}%)")

        if pending_combinations:
            print(f"   ⏳ {len(pending_combinations)} combinations were not attempted")
        if failed_combinations:
            print(f"   ❌ {len(failed_combinations)} combinations failed")
    else:
        print("❌ No training combinations completed successfully")
        if not failed_combinations and pending_combinations:
            print("   ⏳ All combinations are still pending")
        raise Exception("All training combinations failed or were not attempted")


if __name__ == "__main__":
    main()
