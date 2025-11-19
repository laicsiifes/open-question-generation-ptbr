import os
import torch

# Model configuration
MODEL_CONFIG = {
    "llama3.1-8b-instruct": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "tokenizer_id": "meta-llama/Llama-3.1-8B-Instruct",
        "target_modules": ["q_proj", "v_proj"]
    },
    "gemma-7b": {
        "model_id": "google/gemma-7b-it",
        "tokenizer_id": "google/gemma-7b-it",
        "target_modules": ["q_proj", "v_proj"]
    }
}

# Training configuration
TRAINING_CONFIG = {
    "context_only": {
        "generate_answer": False,
        "feed_context_answer_in_prompt": False,
        "output_dir": "./models/context_only",
        "use_metrics": False
    },
    "context_and_answer": {
        "generate_answer": False,
        "feed_context_answer_in_prompt": True,
        "output_dir": "./models/context_and_answer",
        "use_metrics": False
    },
    "generate_qa_pair": {
        "generate_answer": True,
        "feed_context_answer_in_prompt": False,
        "output_dir": "./models/generate_qa_pair",
        "use_metrics": False
    }
}

# LoRA configuration presets for different machine sizes
LORA_CONFIG_PRESETS = {
    "small": {  # For machines with limited VRAM (8GB or less)
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    },
    "medium": {  # For machines with moderate VRAM (16GB)
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    },
    "large": {  # For machines with ample VRAM (24GB+)
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    }
}

# Default LoRA configuration (medium)
LORA_CONFIG = LORA_CONFIG_PRESETS["medium"]

# BitsAndBytes configuration presets for different machine sizes
BNB_CONFIG_PRESETS = {
    "small": {  # For machines with limited VRAM (8GB or less)
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.float16,
        "bnb_4bit_use_double_quant": True  # Additional compression
    },
    "medium": {  # For machines with moderate VRAM (16GB)
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.float16,
        "bnb_4bit_use_double_quant": False
    },
    "large": {  # For machines with ample VRAM (24GB+)
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.float16,
        "bnb_4bit_use_double_quant": False
    }
}

# Get BitsAndBytes configuration
def get_bnb_config(machine_size="medium"):
    return BNB_CONFIG_PRESETS[machine_size]

# Training arguments presets for different machine sizes
TRAINING_ARGS_PRESETS = {
    "small": {  # For machines with limited VRAM (8GB or less)
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "warmup_steps": 10,
        "learning_rate": 2e-4,
        "fp16": True,
        "logging_steps": 25,
        "eval_strategy": "steps",
        "eval_steps": 25,
        "save_strategy": "steps",
        "save_steps": 25,
        "optim": "paged_adamw_8bit",
        "load_best_model_at_end": True,
        "save_total_limit": 2,
        "max_grad_norm": 0.3
    },
    "medium": {  # For machines with moderate VRAM (16GB)
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": False,
        "warmup_steps": 10,
        "learning_rate": 2e-4,
        "fp16": True,
        "logging_steps": 100,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_strategy": "steps",
        "save_steps": 100,
        "optim": "paged_adamw_8bit",
        "load_best_model_at_end": True,
        "save_total_limit": 3,
        "max_grad_norm": 0.5
    },
    "large": {  # For machines with ample VRAM (24GB+)
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": False,
        "warmup_steps": 10,
        "learning_rate": 2e-4,
        "fp16": True,
        "logging_steps": 100,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_strategy": "steps",
        "save_steps": 100,
        "optim": "paged_adamw_8bit",
        "load_best_model_at_end": True,
        "save_total_limit": 5,
        "max_grad_norm": 1.0
    }
}

# Training arguments
def get_training_args(output_dir, num_epochs=1, batch_size=4, machine_size="medium", use_metrics=True):
    # Get preset based on machine size
    args = TRAINING_ARGS_PRESETS[machine_size].copy()
    
    # Add common parameters
    args.update({
        "output_dir": output_dir,
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": batch_size
    })

    
    # For small machines, reduce batch size if it's too large
    if machine_size == "small" and batch_size > 2:
        args["per_device_train_batch_size"] = 2
        print(f"Warning: Reduced batch size to 2 for small machine configuration")
    
    return args

# Generation configuration
def get_generation_config(max_new_tokens=128, temperature=0.7):
    return {
        "num_return_sequences": 1,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "no_repeat_ngram_size": 3,
        "num_beams": 5,
        "repetition_penalty": 1.2,
    }

# Turn off wandb
os.environ["WANDB_DISABLED"] = "true"
