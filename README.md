# Open Question Generation - Portuguese BR

This repository contains the code for a dissertation thesis on **automatic question generation** for Brazilian Portuguese.

## What is Question Generation?

Question generation (QG) is the task of automatically creating questions from a given text or context. This technique has applications in education, reading comprehension, and information retrieval systems.

## Project Structure

- **`data/`** - Contains prompt templates and datasets used for question generation experiments

- **`src/`** - Source code for the project
  - `config.py` - Configuration settings and parameters
  - `generate_questions.py` - Main script for generating questions
  - `models_utils.py` - Utilities for loading and managing language models
  - `evaluation_measures.py` - Metrics and evaluation functions
  - `run_fine_tuning.py` - Fine-tuning scripts for language models
  - `run_eval_models.py` - Evaluation scripts for pretrained models
  - `run_eval_models_peft.py` - Evaluation scripts for PEFT (Parameter-Efficient Fine-Tuning) models
  - `evaluate_pretrained_results.py` - Analysis of pretrained model results
  - `evaluate_all_pretrained.py` - Batch evaluation of multiple pretrained models
  - `evaluate_with_presets.py` - Evaluation using predefined configurations
  - `evaluation/` - Additional evaluation tools and scripts
  - `example_sampler/` - Tools for sampling and managing examples

## Usage

This codebase supports:
- Question generation using pretrained Portuguese language models
- Fine-tuning models for question generation tasks
- Comprehensive evaluation of generated questions
- Parameter-efficient fine-tuning approaches
