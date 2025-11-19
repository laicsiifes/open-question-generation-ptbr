"""
Refactored evaluation agents for question and answer assessment.

This module provides a flexible, async-only evaluation system with strong typing
and configurable paths for cross-dataset evaluation.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Literal, Union

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openrouter import OpenRouterProvider
from tqdm import tqdm as sync_tqdm

from checkpoint_manager import CheckpointManager
from prompts import (
    PromptAnswerAnswerability,
    PromptAnswerCompleteness,
    PromptAnswerCorrectness,
    PromptAnswerRelevance,
    PromptCoherence,
    PromptFluency,
    PromptGrammaticalCorrectness,
)


# Pydantic Models for Configuration and Data Validation
class ExportConfig(BaseModel):
    """Configuration for export-only operations."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    # Export settings
    format: Literal["csv", "json"] = Field(..., description="Export format (csv or json)")
    table: Literal["states", "successful", "failed", "all"] = Field(default="all", description="Which table to export")
    output_path: Path = Field(..., description="Output file or directory path")

    # Optional checkpoint directory
    checkpoint_dir: Optional[Path] = Field(None, description="Checkpoint directory to export from")

    @field_validator('output_path')
    @classmethod
    def validate_output_path(cls, v: Path) -> Path:
        """Validate and resolve output path."""
        if str(v).strip() == "":
            raise ValueError("Output path cannot be empty")

        # Create parent directory if it doesn't exist
        resolved_path = v.resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        return resolved_path

    @field_validator('format')
    @classmethod
    def validate_format_and_table_compatibility(cls, v: str, info) -> str:
        """Validate format and table compatibility."""
        if hasattr(info.data, 'table'):
            table = info.data.get('table')
            if v == "csv" and table == "all":
                raise ValueError("CSV format does not support 'all' table export. Use 'json' format or specify a specific table.")
        return v


class EvaluationConfig(BaseModel):
    """Configuration for evaluation settings."""
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    # Directory paths (no defaults - must be provided)
    results_dir: Path = Field(..., description="Directory containing model predictions")
    output_dir: Path = Field(..., description="Directory for saving evaluations")

    # Dataset and task configuration
    datasets: List[str] = Field(default_factory=lambda: ["fairytale_pt_br_qa", "pira", "squad_pt_v2"])
    task_types: List[str] = Field(default_factory=lambda: ["in_ctx_ans_out_question", "in_ctx_out_question", "in_ctx_out_question_answer"])
    specific_dataset: Optional[str] = Field(None, description="Process only this specific dataset")

    # Valid dataset choices (including cross-dataset combinations)
    VALID_DATASETS: ClassVar[List[str]] = [
        # Standard datasets
        "fairytale_pt_br_qa",
        "pira",
        "squad_pt_v2",
        # Cross-dataset combinations (excluding *_to_squad_pt_v2 due to size)
        "fairytale_pt_br_qa_to_pira",
        "pira_to_fairytale_pt_br_qa",
        "squad_pt_v2_to_fairytale_pt_br_qa",
        "squad_pt_v2_to_pira",
    ]

    # Directory type (for naming conventions)
    dir_type: str = Field(default="ptt5", description="Directory type: 'ptt5' or 'pretrained' (auto-detected from path)")

    # Processing settings
    concurrent_batch_size: int = Field(default=10, ge=1, le=100, description="Number of questions to process concurrently")
    max_questions: Optional[int] = Field(None, ge=1, description="Maximum number of questions to process (for testing)")

    # Checkpoint settings
    resume: bool = Field(default=False, description="Resume from checkpoint")
    retry_failed: bool = Field(default=False, description="Retry previously failed questions")

    # Test mode
    test_mode: bool = Field(default=False, description="Run in test mode with limited scope")

    @field_validator('results_dir', 'output_dir')
    @classmethod
    def validate_paths_exist(cls, v: Path) -> Path:
        """Validate that directories exist or can be created."""
        if str(v).strip() == "":
            raise ValueError("Path cannot be empty")
        return v.resolve()

    @field_validator('specific_dataset')
    @classmethod
    def validate_specific_dataset(cls, v: Optional[str], info) -> Optional[str]:
        """Validate specific dataset is in available datasets."""
        if v is not None:
            # Use VALID_DATASETS if available, otherwise fall back to datasets field
            valid_datasets = cls.VALID_DATASETS if hasattr(cls, 'VALID_DATASETS') else info.data.get('datasets', [])
            if v not in valid_datasets:
                raise ValueError(f"Dataset '{v}' not in valid datasets: {valid_datasets}")
        return v

    def get_filtered_datasets(self) -> List[str]:
        """Get the list of datasets to process based on configuration."""
        if self.test_mode:
            return ["squad_pt_v2"]  # Use a known working dataset for testing
        elif self.specific_dataset:
            return [self.specific_dataset]
        else:
            return self.datasets

    def get_filtered_task_types(self) -> List[str]:
        """Get the list of task types to process based on configuration."""
        if self.test_mode:
            if self.dir_type == "pretrained":
                return ["context_and_answer"]  # Simplified for testing
            else:
                return ["in_ctx_ans_out_question"]  # Simplified for testing
        else:
            return self.task_types

    def normalize_dataset_name(self, dataset_name: str) -> str:
        """Normalize dataset names between ptt5 and pretrained conventions."""
        # Mapping for pretrained to ptt5 conventions
        pretrained_to_ptt5 = {
            "FairytaleQA-translated-ptBR": "fairytale_pt_br_qa",
            "squad2-pt-br-no-impossible-questions": "squad_pt_v2",
            "pira": "pira"
        }

        # Mapping for ptt5 to pretrained conventions
        ptt5_to_pretrained = {
            "fairytale_pt_br_qa": "FairytaleQA-translated-ptBR",
            "squad_pt_v2": "squad2-pt-br-no-impossible-questions",
            "pira": "pira"
        }

        if self.dir_type == "pretrained":
            # Convert from potential ptt5 name to pretrained name
            return ptt5_to_pretrained.get(dataset_name, dataset_name)
        else:
            # Convert from potential pretrained name to ptt5 name
            return pretrained_to_ptt5.get(dataset_name, dataset_name)

    def normalize_task_type(self, task_type: str) -> str:
        """Normalize task type names between ptt5 and pretrained conventions."""
        # Mapping for pretrained to ptt5 conventions
        pretrained_to_ptt5 = {
            "context_only": "in_ctx_out_question",
            "context_and_answer": "in_ctx_ans_out_question",
            "generate_qa_pair": "in_ctx_out_question_answer"
        }

        # Mapping for ptt5 to pretrained conventions
        ptt5_to_pretrained = {
            "in_ctx_out_question": "context_only",
            "in_ctx_ans_out_question": "context_and_answer",
            "in_ctx_out_question_answer": "generate_qa_pair"
        }

        if self.dir_type == "pretrained" or self.dir_type == "llms":
            # If we're in pretrained dir, convert ptt5 names to pretrained names
            return ptt5_to_pretrained.get(task_type, task_type)
        else:
            # If we're in ptt5 dir, convert pretrained names to ptt5 names
            return pretrained_to_ptt5.get(task_type, task_type)


class Criteria(Enum):
    """Evaluation criteria enumeration."""
    FLUENCY = "fluency"
    GRAMMATICAL_CORRECTNESS = "grammatical_correctness"
    COHERENCE = "coherence"
    ANSWER_ANSWERABILITY = "answer_answerability"
    ANSWER_CORRECTNESS = "answer_correctness"
    ANSWER_RELEVANCE = "answer_relevance"
    ANSWER_COMPLETENESS = "answer_completeness"


class Evaluation(BaseModel):
    """Model for question evaluation results."""
    model_config = ConfigDict(str_strip_whitespace=True)

    score: int = Field(..., ge=1, le=5, description="Evaluation score (1-5)")
    explanation: str = Field(..., min_length=1, description="Detailed explanation")
    criteria: Criteria = Field(..., description="Evaluation criteria")
    question: str = Field(..., min_length=1, description="Question being evaluated")
    overall_feedback: str = Field(..., min_length=1, description="Overall feedback")


class AnswerEvaluation(BaseModel):
    """Model for answer evaluation results."""
    model_config = ConfigDict(str_strip_whitespace=True)

    score: int = Field(..., ge=1, le=5, description="Evaluation score (1-5)")
    explanation: str = Field(..., min_length=1, description="Detailed explanation")
    criteria: Criteria = Field(..., description="Evaluation criteria")
    answer: str = Field(..., min_length=1, description="Answer being evaluated")
    overall_feedback: str = Field(..., min_length=1, description="Overall feedback")


class QuestionData(BaseModel):
    """Model for question data validation."""
    model_config = ConfigDict(str_strip_whitespace=True)

    id: Union[str, int] = Field(..., description="Question identifier")
    context: str = Field(..., min_length=1, description="Context text")
    generated_question: str = Field(..., min_length=1, description="Generated question")
    generated_answer: Optional[str] = Field(None, description="Generated answer if available")


class EvaluationResult(BaseModel):
    """Model for complete evaluation results."""
    model_config = ConfigDict(str_strip_whitespace=True)

    dataset_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    scenario: str = Field(..., min_length=1)
    question_id: Union[str, int] = Field(...)
    context: str = Field(..., min_length=1)
    generated_question: str = Field(..., min_length=1)

    # Question evaluation scores
    fluency_score: int = Field(..., ge=1, le=5)
    fluency_explanation: str = Field(..., min_length=1)
    grammar_score: int = Field(..., ge=1, le=5)
    grammar_explanation: str = Field(..., min_length=1)
    coherence_score: int = Field(..., ge=1, le=5)
    coherence_explanation: str = Field(..., min_length=1)
    answerability_score: int = Field(..., ge=1, le=5)
    answerability_explanation: str = Field(..., min_length=1)

    # Optional answer fields
    generated_answer: Optional[str] = None
    answer_correctness_score: Optional[int] = Field(None, ge=1, le=5)
    answer_correctness_explanation: Optional[str] = None
    answer_relevance_score: Optional[int] = Field(None, ge=1, le=5)
    answer_relevance_explanation: Optional[str] = None
    answer_completeness_score: Optional[int] = Field(None, ge=1, le=5)
    answer_completeness_explanation: Optional[str] = None


class EvaluationAgent:
    """Main evaluation agent that coordinates question and answer evaluations."""

    def __init__(self, config: EvaluationConfig):
        """Initialize the evaluation agent with configuration."""
        load_dotenv()

        self.config = config

        # Auto-detect directory type based on path
        results_path_str = str(self.config.results_dir)
        if self.config.dir_type == "ptt5":
            if "/pretrained" in results_path_str or "\\pretrained" in results_path_str:
                self.config.dir_type = "pretrained"
                logging.info(f"Directory type auto-detected: 'pretrained' (from path: {self.config.results_dir})")
            elif "/cross_dataset" in results_path_str or "\\cross_dataset" in results_path_str:
                # cross_dataset uses ptt5 nomenclature
                self.config.dir_type = "ptt5"
                logging.info(f"Directory type set: 'ptt5' for cross_dataset evaluation")
            elif "/ptt5" in results_path_str or "\\ptt5" in results_path_str:
                self.config.dir_type = "ptt5"
                logging.info(f"Directory type confirmed: 'ptt5' for standard PTT5 evaluation")

        # Validate configuration paths
        if not self.config.results_dir.exists():
            raise ValueError(f"Results directory not found: {self.config.results_dir}")

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = self.config.output_dir / 'checkpoints'

        # Initialize checkpoint manager
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)

        # Initialize AI model and agents
        self._setup_agents()

    def _setup_agents(self) -> None:
        """Set up the AI agents for evaluation."""
        # Get API key
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        # Initialize model
        open_router = OpenRouterProvider(api_key=api_key)
        model = OpenAIModel("openai/gpt-4o-mini", provider=open_router)
        kwargs = {
            "retries": 3,
            "output_retries": 3,
        }
        # Question evaluation agents
        self.fluency_agent = Agent(
            model,
            deps_type=int,
            output_type=Evaluation,
            system_prompt=PromptFluency().get_prompt(),
            **kwargs
        )

        self.grammatical_correctness_agent = Agent(
            model,
            deps_type=int,
            output_type=Evaluation,
            system_prompt=PromptGrammaticalCorrectness().get_prompt(),
            **kwargs
        )

        self.coherence_agent = Agent(
            model,
            deps_type=int,
            output_type=Evaluation,
            system_prompt=PromptCoherence().get_prompt(),
            **kwargs
        )

        self.answer_answerability_agent = Agent(
            model,
            deps_type=int,
            output_type=Evaluation,
            system_prompt=PromptAnswerAnswerability().get_prompt(),
            **kwargs
        )

        # Answer evaluation agents
        self.answer_correctness_agent = Agent(
            model,
            deps_type=int,
            output_type=AnswerEvaluation,
            system_prompt=PromptAnswerCorrectness().get_prompt(),
            **kwargs
        )

        self.answer_relevance_agent = Agent(
            model,
            deps_type=int,
            output_type=AnswerEvaluation,
            system_prompt=PromptAnswerRelevance().get_prompt(),
            **kwargs
        )

        self.answer_completeness_agent = Agent(
            model,
            deps_type=int,
            output_type=AnswerEvaluation,
            system_prompt=PromptAnswerCompleteness().get_prompt(),
            **kwargs
        )

    async def evaluate_question(self, question: str, context: str) -> Dict[str, Any]:
        """Evaluate a question using all question-specific criteria."""
        message = f"Contexto: {context}\nPergunta: {question}"

        # Run all agents concurrently
        results = await asyncio.gather(
            self.fluency_agent.run(user_prompt=message),
            self.grammatical_correctness_agent.run(user_prompt=message),
            self.coherence_agent.run(user_prompt=message),
            self.answer_answerability_agent.run(user_prompt=message)
        )

        fluency_result, grammar_result, coherence_result, answerability_result = results

        return {
            'fluency': fluency_result,
            'grammar': grammar_result,
            'coherence': coherence_result,
            'answerability': answerability_result
        }

    async def evaluate_answer(self, answer: str, question: str, context: str) -> Dict[str, Any]:
        """Evaluate an answer using answer-specific criteria."""
        message = f"Contexto: {context}\nPergunta: {question}\nResposta: {answer}"

        # Run all answer evaluation agents concurrently
        results = await asyncio.gather(
            self.answer_correctness_agent.run(user_prompt=message),
            self.answer_relevance_agent.run(user_prompt=message),
            self.answer_completeness_agent.run(user_prompt=message)
        )

        correctness_result, relevance_result, completeness_result = results

        return {
            'correctness': correctness_result,
            'relevance': relevance_result,
            'completeness': completeness_result
        }

    def load_questions_from_json(self, file_path: Path) -> List[QuestionData]:
        """Load and validate questions from a JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Filter out empty questions and validate data
        valid_questions = []
        for item in data:
            if item.get('generated_question') and item.get('generated_question').strip():
                try:
                    # Add ID if missing
                    if 'id' not in item:
                        item['id'] = str(hash(str(item)))

                    question_data = QuestionData(**item)
                    valid_questions.append(question_data)
                except Exception as e:
                    logging.warning(f"Skipping invalid question data in {file_path.name}: {str(e)[:100]}")
                    continue

        return valid_questions

    async def evaluate_single_question(
        self,
        question_data: QuestionData,
        dataset_name: str,
        model_name: str,
        scenario: str
    ) -> Optional[EvaluationResult]:
        """Evaluate a single question and return the result."""
        question_id = question_data.id

        # Check if already processed (when using checkpoint)
        if not self.checkpoint_manager.should_process_question(
            dataset_name, model_name, scenario, question_id,
            retry_failed=self.config.retry_failed
        ):
            logging.debug(f"Question {question_id} already completed - skipping")
            return None

        try:
            # Evaluate the question
            eval_results = await self.evaluate_question(
                question_data.generated_question,
                question_data.context
            )

            result_data = {
                'dataset_name': dataset_name,
                'model_name': model_name,
                'scenario': scenario,
                'question_id': question_data.id,
                'context': question_data.context,
                'generated_question': question_data.generated_question,
                'fluency_score': eval_results['fluency'].output.score,
                'fluency_explanation': eval_results['fluency'].output.explanation,
                'grammar_score': eval_results['grammar'].output.score,
                'grammar_explanation': eval_results['grammar'].output.explanation,
                'coherence_score': eval_results['coherence'].output.score,
                'coherence_explanation': eval_results['coherence'].output.explanation,
                'answerability_score': eval_results['answerability'].output.score,
                'answerability_explanation': eval_results['answerability'].output.explanation
            }

            # If this scenario includes answers, evaluate the answer too
            if question_data.generated_answer and question_data.generated_answer.strip():
                answer_eval_results = await self.evaluate_answer(
                    question_data.generated_answer,
                    question_data.generated_question,
                    question_data.context
                )

                result_data.update({
                    'generated_answer': question_data.generated_answer,
                    'answer_correctness_score': answer_eval_results['correctness'].output.score,
                    'answer_correctness_explanation': answer_eval_results['correctness'].output.explanation,
                    'answer_relevance_score': answer_eval_results['relevance'].output.score,
                    'answer_relevance_explanation': answer_eval_results['relevance'].output.explanation,
                    'answer_completeness_score': answer_eval_results['completeness'].output.score,
                    'answer_completeness_explanation': answer_eval_results['completeness'].output.explanation
                })

            # Validate result with Pydantic model
            result = EvaluationResult(**result_data)

            # Mark as successful in checkpoint
            self.checkpoint_manager.mark_successful(
                dataset_name, model_name, scenario, question_id, result.model_dump()
            )

            return result

        except Exception as e:
            error_msg = str(e)

            # Check if this is a moderation error (403 Forbidden)
            if 'status_code: 403' in error_msg and 'flagged' in error_msg:
                logging.warning(f"Question {question_id} flagged by content moderation - assigning minimum scores")

                # Create a result with score 0 for all aspects
                zero_result_data = {
                    'dataset_name': dataset_name,
                    'model_name': model_name,
                    'scenario': scenario,
                    'question_id': question_data.id,
                    'context': question_data.context,
                    'generated_question': question_data.generated_question,
                    'fluency_score': 1,  # Use 1 instead of 0 to satisfy Pydantic validation
                    'fluency_explanation': 'Content flagged by OpenAI moderation',
                    'grammar_score': 1,
                    'grammar_explanation': 'Content flagged by OpenAI moderation',
                    'coherence_score': 1,
                    'coherence_explanation': 'Content flagged by OpenAI moderation',
                    'answerability_score': 1,
                    'answerability_explanation': 'Content flagged by OpenAI moderation'
                }

                # If this scenario includes answers, add score 1 for answer aspects too
                if question_data.generated_answer and question_data.generated_answer.strip():
                    zero_result_data.update({
                        'generated_answer': question_data.generated_answer,
                        'answer_correctness_score': 1,
                        'answer_correctness_explanation': 'Content flagged by OpenAI moderation',
                        'answer_relevance_score': 1,
                        'answer_relevance_explanation': 'Content flagged by OpenAI moderation',
                        'answer_completeness_score': 1,
                        'answer_completeness_explanation': 'Content flagged by OpenAI moderation'
                    })

                result = EvaluationResult(**zero_result_data)

                # Mark as successful with score 1 (not failed)
                self.checkpoint_manager.mark_successful(
                    dataset_name, model_name, scenario, question_id, result.model_dump()
                )

                return result
            else:
                # Other errors - treat as failure
                logging.error(f"Evaluation failed for question {question_id}: {str(e)[:200]}")

                # Mark as failed in checkpoint
                self.checkpoint_manager.mark_failed(
                    dataset_name, model_name, scenario, question_id, error_msg, question_data.model_dump()
                )

                return None

    async def evaluate_questions_batch(
        self,
        questions: List[QuestionData],
        dataset_name: str,
        model_name: str,
        scenario: str
    ) -> List[EvaluationResult]:
        """Evaluate a batch of questions and save results to checkpoint."""
        batch_results = []

        # Filter questions based on checkpoint if resuming
        if self.config.resume or self.config.retry_failed:
            # Initialize checkpoint state for all questions
            question_ids = [q.id for q in questions]
            self.checkpoint_manager.initialize_questions(dataset_name, model_name, scenario, question_ids)

            # Filter to only pending/failed questions
            questions_to_process = []
            for question in questions:
                if self.checkpoint_manager.should_process_question(
                    dataset_name, model_name, scenario, question.id,
                    retry_failed=self.config.retry_failed
                ):
                    questions_to_process.append(question)

            if not questions_to_process:
                skipped_count = len(questions)
                logging.info(f"All {skipped_count} questions already completed for {dataset_name}/{model_name}/{scenario}")
                return []
        else:
            questions_to_process = questions
            # Initialize checkpoint for new run
            question_ids = [q.id for q in questions]
            self.checkpoint_manager.initialize_questions(dataset_name, model_name, scenario, question_ids)

        total_questions = len(questions_to_process)
        original_count = len(questions)

        if (self.config.resume or self.config.retry_failed) and total_questions != original_count:
            skipped_count = original_count - total_questions
            logging.info(f"Processing {total_questions} questions for {dataset_name}/{model_name}/{scenario} ({skipped_count} already completed)")
        else:
            logging.info(f"Processing {total_questions} questions for {dataset_name}/{model_name}/{scenario}")

        # Process questions in concurrent batches
        # Create progress bar with clear naming
        pbar = sync_tqdm(
            total=total_questions,
            desc=f"{dataset_name}/{model_name}/{scenario}",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )

        try:
            # Process in batches
            for i in range(0, total_questions, self.config.concurrent_batch_size):
                batch = questions_to_process[i:i + self.config.concurrent_batch_size]

                # Create concurrent tasks for this batch
                tasks = [
                    self.evaluate_single_question(question_data, dataset_name, model_name, scenario)
                    for question_data in batch
                ]

                # Execute batch concurrently
                batch_results_raw = await asyncio.gather(*tasks, return_exceptions=True)

                # Process results
                for j, result in enumerate(batch_results_raw):
                    if isinstance(result, Exception):
                        question_data = batch[j]
                        question_id = question_data.id
                        error_msg = str(result)
                        logging.error(f"Batch evaluation error for question {question_id}: {str(result)[:200]}")

                        # Mark as failed in checkpoint since the coroutine exception bypassed the internal try/catch
                        self.checkpoint_manager.mark_failed(
                            dataset_name, model_name, scenario, question_id, error_msg, question_data.model_dump()
                        )
                    elif result is not None:
                        batch_results.append(result)

                # Update progress bar
                pbar.update(len(batch))
        finally:
            pbar.close()

        return batch_results

    async def process_single_model(
        self,
        json_file: Path,
        dataset_name: str,
        scenario: str
    ) -> List[EvaluationResult]:
        """Process a single model file."""
        model_name = json_file.stem.replace('_predictions', '')
        logging.info(f"Starting evaluation for model: {model_name} ({dataset_name}/{scenario})")

        try:
            questions = self.load_questions_from_json(json_file)
            original_count = len(questions)

            if self.config.max_questions:
                questions = questions[:self.config.max_questions]
                logging.info(f"Limited to {len(questions)} questions (from {original_count} total) due to max_questions setting")

            logging.info(f"Loaded {len(questions)} questions from {json_file.name}")
            print(f"    📄 {model_name}: {len(questions)} questions loaded")

            if questions:
                batch_results = await self.evaluate_questions_batch(
                    questions,
                    dataset_name,
                    model_name,
                    scenario
                )
                logging.info(f"Model {model_name} completed: {len(batch_results)} evaluations")
                return batch_results
            else:
                logging.warning(f"No valid questions found in {json_file.name}")
                print(f"    ❌ {model_name}: No valid questions found")
                return []

        except Exception as e:
            logging.error(f"Failed to process {json_file.name}: {str(e)[:200]}")
            print(f"    ❌ {model_name}: Failed to load - {str(e)[:100]}")
            return []

    async def process_dataset_task(self, task_dir: Path, dataset_name: str) -> List[EvaluationResult]:
        """Process all models in a specific dataset/task directory."""
        logging.info(f"Checking task directory: {task_dir}")

        if not task_dir.exists():
            logging.warning(f"Task directory not found: {task_dir}")
            print(f"  ❌ Directory not found: {task_dir}")
            return []

        # List all files to debug
        all_files = list(task_dir.glob('*'))
        logging.info(f"Files in {task_dir}: {[f.name for f in all_files[:10]]}")  # Show first 10 files

        json_files = list(task_dir.glob('*_predictions.json'))
        if not json_files:
            logging.warning(f"No prediction files (*_predictions.json) found in {task_dir}")
            print(f"  ❌ No *_predictions.json files in {task_dir}")
            if all_files:
                print(f"      Found {len(all_files)} other files: {[f.name for f in all_files[:5]]}")
            return []

        logging.info(f"Found prediction files: {[f.name for f in json_files]}")

        all_results = []

        # Normalize the task type back to standard naming for reporting
        task_type_normalized = self._normalize_task_type_for_reporting(task_dir.name)

        print(f"  {dataset_name}/{task_type_normalized}: {len(json_files)} models")
        logging.info(f"Processing {len(json_files)} models sequentially for {dataset_name}/{task_type_normalized}")

        # Process models sequentially (one at a time)
        model_results = []
        for json_file in json_files:
            try:
                result = await self.process_single_model(json_file, dataset_name, task_type_normalized)
                model_results.append(result)
            except Exception as e:
                # Handle exceptions the same way as before
                model_results.append(e)

        # Collect results and handle exceptions
        for i, result in enumerate(model_results):
            if isinstance(result, Exception):
                model_name = json_files[i].stem.replace('_predictions', '')
                logging.error(f"Model evaluation failed: {model_name} ({dataset_name}/{task_type_normalized}) - {str(result)[:200]}")
            else:
                all_results.extend(result)

        logging.info(f"Completed {dataset_name}/{task_type_normalized}: {len(all_results)} evaluations")
        return all_results

    def _normalize_task_type_for_reporting(self, task_type: str) -> str:
        """Normalize task type to standard naming for consistent reporting."""
        # Always convert to ptt5 convention for consistent reporting
        pretrained_to_ptt5 = {
            "context_only": "in_ctx_out_question",
            "context_and_answer": "in_ctx_ans_out_question",
            "generate_qa_pair": "in_ctx_out_question_answer"
        }
        return pretrained_to_ptt5.get(task_type, task_type)

    async def process_dataset_worker(self, dataset_name: str) -> List[EvaluationResult]:
        """Worker function to process a single dataset with all its task types."""
        task_types = self.config.get_filtered_task_types()

        # Normalize the dataset name for the actual directory
        actual_dataset_name = self.config.normalize_dataset_name(dataset_name)

        logging.info(f"Starting dataset evaluation: {dataset_name} (directory: {actual_dataset_name})")
        logging.info(f"Task types to process: {task_types}")
        logging.info(f"Batch size: {self.config.concurrent_batch_size} questions per batch")

        dataset_results = []

        # Create tasks for all task types to run concurrently
        task_type_tasks = []
        for task_type in task_types:
            # Normalize the task type for the actual directory
            actual_task_type = self.config.normalize_task_type(task_type)
            task = self.process_dataset_task(
                self.config.results_dir / actual_dataset_name / actual_task_type,
                dataset_name  # Keep original name for reporting
            )
            task_type_tasks.append(task)

        # Run all task types concurrently
        print(f"\n{dataset_name}: Processing {len(task_types)} task types...")
        logging.info(f"Running {len(task_types)} task types concurrently for {dataset_name}")
        task_type_results = await asyncio.gather(*task_type_tasks, return_exceptions=True)

        # Collect results
        for i, result in enumerate(task_type_results):
            if isinstance(result, Exception):
                logging.error(f"Task type evaluation failed: {task_types[i]} ({dataset_name}) - {str(result)[:200]}")
            else:
                dataset_results.extend(result)
                logging.info(f"Completed task type {task_types[i]} for {dataset_name}: {len(result)} evaluations")

        logging.info(f"Dataset {dataset_name} completed: {len(dataset_results)} total evaluations")
        return dataset_results

    async def process_all_datasets(self) -> List[EvaluationResult]:
        """Process all datasets and models, evaluating generated questions."""
        datasets = self.config.get_filtered_datasets()

        # Start processing with clear configuration logging
        logging.info(f"=== EVALUATION SESSION STARTED ===")
        logging.info(f"Datasets to process: {datasets}")
        logging.info(f"Task types per dataset: {len(self.config.get_filtered_task_types())}")
        logging.info(f"Concurrent batch size: {self.config.concurrent_batch_size} questions")
        logging.info(f"Resume mode: {self.config.resume} | Retry failed: {self.config.retry_failed}")

        print(f"\nProcessing {len(datasets)} datasets × {len(self.config.get_filtered_task_types())} task types...")

        tasks = [
            self.process_dataset_worker(dataset_name)
            for dataset_name in datasets
        ]

        # Run all dataset workers concurrently
        dataset_results_raw = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect all results, handling any exceptions
        all_results = []
        for i, result in enumerate(dataset_results_raw):
            if isinstance(result, Exception):
                logging.error(f"Dataset evaluation failed: {datasets[i]} - {str(result)[:200]}")
            else:
                all_results.extend(result)
                logging.info(f"Dataset {datasets[i]} completed successfully: {len(result)} evaluations")

        dataset_results = all_results

        # Finalize and save results
        logging.info("Finalizing evaluation results...")
        self.checkpoint_manager.force_flush()

        # Load all successful results from checkpoint
        all_successful = self.checkpoint_manager.load_successful_results()

        logging.info(f"Total successful evaluations: {len(all_successful)}")
        logging.info(f"New evaluations from this session: {len(dataset_results)}")

        # Save results to CSV
        if all_successful:
            # Create filename suffix based on dataset selection
            filename_suffix = f"_{self.config.specific_dataset}" if self.config.specific_dataset else ""
            filename_suffix += "_test" if self.config.test_mode else ""
            self.save_results(all_successful, filename_suffix)
            print(f"\n✓ Saved {len(all_successful)} total evaluations to CSV")
        else:
            logging.warning("No evaluation results available to save")

        return dataset_results

    def save_results(self, results: List[Dict], filename_suffix: str = "") -> None:
        """Save evaluation results to CSV file."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(results)
        output_file = self.config.output_dir / f'all_question_evaluations{filename_suffix}.csv'
        df.to_csv(output_file, index=False)
        logging.info(f"Results saved: {len(df)} evaluations written to {output_file.name}")


def create_export_config_from_args(args: argparse.Namespace) -> ExportConfig:
    """Create an ExportConfig from command line arguments."""
    if not args.export_only:
        raise ValueError("Export config can only be created in export-only mode")

    # Determine checkpoint directory
    checkpoint_dir = None
    if args.output_dir:
        checkpoint_dir = Path(args.output_dir) / 'checkpoints'
    elif args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
    else:
        # Search for checkpoint directories in common locations
        current_dir = Path.cwd()
        project_root = current_dir

        # Try to find project root by looking for common project files
        for parent in [current_dir] + list(current_dir.parents):
            if (parent / 'data').exists() or (parent / '.git').exists():
                project_root = parent
                break

        search_paths = [
            current_dir / 'checkpoints',
            project_root / 'checkpoints',
            project_root / 'data' / 'outputs' / 'ptt5' / 'agent_evaluations' / 'checkpoints',
            project_root / 'data' / 'outputs' / 'pretrained' / 'agent_evaluations' / 'checkpoints',
            project_root / 'data' / 'outputs' / 'cross_dataset' / 'agent_evaluations' / 'checkpoints',
        ]

        for path in search_paths:
            if path.exists() and path.is_dir():
                checkpoint_dir = path
                break

        if checkpoint_dir is None:
            raise ValueError("No checkpoint directory found. Use --output-dir or --checkpoint-dir to specify one.")

    if not checkpoint_dir.exists():
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    config_data = {
        'format': args.format,
        'table': args.table,
        'output_path': Path(args.output),
        'checkpoint_dir': checkpoint_dir,
    }

    return ExportConfig(**config_data)


async def run_export_only(export_config: ExportConfig) -> None:
    """Run export-only operation without evaluation."""
    print("\n=== Export Mode ===\n")
    print(f"Format: {export_config.format.upper()}")
    print(f"Table: {export_config.table}")
    print(f"Output: {export_config.output_path}")
    print(f"Checkpoint directory: {export_config.checkpoint_dir}")

    try:
        # Initialize checkpoint manager
        checkpoint_manager = CheckpointManager(export_config.checkpoint_dir)

        # Perform export based on format
        if export_config.format == "csv":
            if export_config.table == "all":
                raise ValueError("CSV format does not support 'all' table export")

            print(f"\nExporting {export_config.table} table to CSV...")
            checkpoint_manager.export_to_csv(
                export_config.output_path,
                export_config.table  # type: ignore  # Literal already validated
            )

        elif export_config.format == "json":
            if export_config.table == "all":
                print("\nExporting all tables to single JSON file...")
                checkpoint_manager.export_all_to_single_json(export_config.output_path)
            else:
                print(f"\nExporting {export_config.table} table to JSON...")
                checkpoint_manager.export_to_json(
                    export_config.output_path,
                    export_config.table  # type: ignore  # Literal already validated
                )

        # Get and display statistics
        stats = checkpoint_manager.get_statistics()
        print("\n=== Export Complete ===\n")
        print(f"Export statistics from checkpoint:")
        print(f"  Total questions: {stats.get('total_questions', 0)}")
        print(f"  Successfully evaluated: {stats.get('total_successful', 0)}")
        print(f"  Failed: {stats.get('total_failed', 0)}")
        print(f"  Pending: {stats.get('total_pending', 0)}")
        print(f"  Success rate: {stats.get('completion_rate', '0%')}")
        print(f"\nData exported to: {export_config.output_path}")

    except Exception as e:
        print(f"\nERROR: Export failed - {str(e)}")
        logging.error(f"Export operation failed: {str(e)}")
        raise


# CLI Interface
def create_evaluation_config_from_args(args: argparse.Namespace) -> EvaluationConfig:
    """Create an EvaluationConfig from command line arguments."""
    config_data = {
        'results_dir': Path(args.results_dir),
        'output_dir': Path(args.output_dir),
        'specific_dataset': args.dataset,
        'concurrent_batch_size': args.batch_size,
        'resume': args.resume,
        'retry_failed': args.retry_failed,
        'test_mode': args.test,
        'dir_type': getattr(args, 'dir_type', 'ptt5'),  # Safer getattr usage
    }

    if args.test:
        config_data['max_questions'] = 3

    return EvaluationConfig(**config_data)


async def main() -> None:
    """Main entry point for the evaluation script."""
    parser = argparse.ArgumentParser(description='Evaluate generated questions using multiple criteria')
    parser.add_argument('--test', action='store_true', help='Run in test mode (small subset)')
    parser.add_argument('--dataset', type=str,
                       choices=EvaluationConfig.VALID_DATASETS,
                       help='Process only a specific dataset (includes standard and cross-dataset combinations)')
    parser.add_argument('--batch-size', type=int, default=10,
                       help='Number of questions to process concurrently (default: 10)')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from checkpoint, skipping already completed questions')
    parser.add_argument('--retry-failed', action='store_true',
                       help='Retry previously failed questions')
    parser.add_argument('--show-stats', action='store_true',
                       help='Show checkpoint statistics and exit')
    parser.add_argument('--results-dir', type=str, required=False,
                       help='Directory containing model predictions')
    parser.add_argument('--output-dir', type=str, required=False,
                       help='Directory for saving evaluations')
    parser.add_argument('--dir-type', type=str, choices=['ptt5', 'pretrained'], default='ptt5',
                       help='Directory naming convention type (default: ptt5, auto-detected based on path)')

    # Export-only mode arguments
    parser.add_argument('--export-only', action='store_true',
                       help='Run in export-only mode (skip evaluation, only export checkpoint data)')
    parser.add_argument('--format', type=str, choices=['csv', 'json'], default='json',
                       help='Export format (default: json)')
    parser.add_argument('--table', type=str, choices=['states', 'successful', 'failed', 'all'], default='all',
                       help='Which table to export (default: all)')
    parser.add_argument('--output', type=str,
                       help='Output file path (required for export-only mode)')
    parser.add_argument('--checkpoint-dir', type=str,
                       help='Checkpoint directory to export from (auto-detected if not provided)')

    args = parser.parse_args()

    # Handle export-only mode first
    if args.export_only:
        if not args.output:
            print("Error: --output is required in export-only mode")
            print("Usage: python agents.py --export-only --format json --output results.json [--table all]")
            print("   or: python agents.py --export-only --format csv --table states --output states.csv")
            sys.exit(1)

        # Validate CSV + all table combination early
        if args.format == 'csv' and args.table == 'all':
            print("Error: CSV format does not support 'all' table export")
            print("Use --format json for all tables, or specify a specific table with CSV")
            print("Available tables for CSV: states, successful, failed")
            sys.exit(1)

        try:
            export_config = create_export_config_from_args(args)
            print(f"Export configuration created successfully")

            # Setup minimal logging for export mode
            logging.basicConfig(
                level=logging.INFO,
                format='%(levelname)s: %(message)s',
                handlers=[logging.StreamHandler(sys.stderr)]
            )

            # Run export operation
            await run_export_only(export_config)
            return

        except Exception as e:
            print(f"Export Error: {e}")
            print("Please check your arguments and try again.")
            sys.exit(1)

    # Show statistics if requested
    if args.show_stats:
        def find_checkpoint_directories():
            """Find all checkpoint directories in common locations."""
            search_paths = []

            # If output_dir provided, use it
            if args.output_dir:
                search_paths.append(Path(args.output_dir) / 'checkpoints')

            # Search in current directory and common data locations
            current_dir = Path.cwd()
            search_paths.extend([
                current_dir / 'checkpoints',
                current_dir / 'data' / 'outputs' / 'ptt5' / 'agent_evaluations' / 'checkpoints',
                current_dir / 'data' / 'outputs' / 'pretrained' / 'agent_evaluations' / 'checkpoints',
                current_dir / 'data' / 'outputs' / 'cross_dataset' / 'agent_evaluations' / 'checkpoints',
            ])

            # Find existing checkpoint directories
            found_dirs = [path for path in search_paths if path.exists() and path.is_dir()]
            return found_dirs

        checkpoint_dirs = find_checkpoint_directories()

        if not checkpoint_dirs:
            print("No checkpoint directories found.")
            print("Searched in:")
            if args.output_dir:
                print(f"  - {Path(args.output_dir) / 'checkpoints'}")
            print(f"  - {Path.cwd() / 'checkpoints'}")
            print(f"  - {Path.cwd() / 'data' / 'outputs' / '*' / 'agent_evaluations' / 'checkpoints'}")
            print("\nRun an evaluation first to generate checkpoint data, or specify --output-dir.")
            sys.exit(1)

        # Show stats for all found directories
        for checkpoint_dir in checkpoint_dirs:
            print(f"\n{'='*60}")
            print(f"Checkpoint Statistics from: {checkpoint_dir}")
            print(f"{'='*60}")

            try:
                checkpoint_mgr = CheckpointManager(checkpoint_dir)
                stats = checkpoint_mgr.get_statistics()

                print(f"  Total Questions: {stats.get('total_questions', 0)}")
                print(f"  Successfully Evaluated: {stats.get('total_successful', 0)}")
                print(f"  Failed: {stats.get('total_failed', 0)}")
                print(f"  Pending: {stats.get('total_pending', 0)}")
                print(f"  Success Rate: {stats.get('completion_rate', '0%')}")

                # Show additional stats if available
                additional_stats = {k: v for k, v in stats.items()
                                  if k not in ['total_questions', 'total_successful', 'total_failed', 'total_pending', 'completion_rate']}

                if additional_stats:
                    print(f"  Additional Statistics:")
                    for key, value in additional_stats.items():
                        print(f"    {key}: {value}")

            except Exception as e:
                print(f"  Error reading checkpoint data: {e}")

        sys.exit(0)

    # Validate required arguments for evaluation operations (non-stats, non-export)
    if not args.results_dir:
        print("Error: --results-dir is required for evaluation mode")
        print("Usage: python agents.py --results-dir <path> --output-dir <path> [options]")
        print("   or: python agents.py --show-stats [--output-dir <path>]")
        print("   or: python agents.py --export-only --format json --output results.json")
        sys.exit(1)

    if not args.output_dir:
        print("Error: --output-dir is required for evaluation mode")
        print("Usage: python agents.py --results-dir <path> --output-dir <path> [options]")
        print("   or: python agents.py --show-stats [--output-dir <path>]")
        print("   or: python agents.py --export-only --format json --output results.json")
        sys.exit(1)

    # Create configuration
    try:
        config = create_evaluation_config_from_args(args)
    except Exception as e:
        print(f"Configuration Error: {e}")
        print("Please check your command line arguments and try again.")
        sys.exit(1)

    # Setup logging
    log_file = config.output_dir / 'agent_evaluation.log'

    # Clear any existing handlers
    logging.root.handlers = []

    # File handler - comprehensive logging with timestamps
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))

    # Console handler - warnings and errors only
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))

    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler, console_handler]
    )

    # Log the session start
    logging.info("Agent evaluation session started")
    logging.info(f"Log file: {log_file}")

    # Silence HTTP-related loggers
    http_loggers = [
        'httpx', 'httpx._client', 'httpx._transports.default',
        'httpcore', 'httpcore._sync.http11', 'httpcore._sync.connection_pool',
        'openai', 'openai._base_client', 'openai._client',
        'pydantic_ai', 'pydantic_ai.models', 'pydantic_ai.providers',
        'urllib3', 'urllib3.connectionpool', 'urllib3.poolmanager',
        'requests', 'requests.packages.urllib3',
        'aiohttp', 'aiohttp.client',
        'openrouter'
    ]

    for logger_name in http_loggers:
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False

    # Print and log configuration info
    print("\n=== Agent Evaluation Configuration ===")

    if config.test_mode:
        print("Running in TEST MODE - processing only a small subset")
        logging.info("Test mode enabled - limited question processing")

    if config.specific_dataset:
        print(f"Processing only dataset: {config.specific_dataset}")
        logging.info(f"Single dataset mode: {config.specific_dataset}")
    else:
        print(f"Processing all datasets: {', '.join(config.get_filtered_datasets())}")
        logging.info(f"Multi-dataset mode: {config.get_filtered_datasets()}")

    print(f"Directory type: {config.dir_type}")
    print(f"Concurrent batch size: {config.concurrent_batch_size} questions")
    logging.info(f"Configuration - Directory type: {config.dir_type}, Batch size: {config.concurrent_batch_size}")

    if config.resume:
        print("RESUME MODE: Will skip already completed questions")
        logging.info("Resume mode enabled - will skip completed questions")

    if config.retry_failed:
        print("RETRY MODE: Will retry previously failed questions")
        logging.info("Retry mode enabled - will retry failed questions")

    print(f"Results directory: {config.results_dir}")
    print(f"Output directory: {config.output_dir}")
    logging.info(f"Paths - Results: {config.results_dir}, Output: {config.output_dir}")

    # Initialize and run evaluation agent
    try:
        print("\n=== Starting Evaluation ===")
        logging.info("Initializing evaluation agent...")

        agent = EvaluationAgent(config)
        logging.info("Agent initialized successfully")

        print("Agent initialized. Beginning dataset processing...")
        results = await agent.process_all_datasets()

        print(f"\n=== Evaluation Complete ===")
        print(f"New questions processed in this session: {len(results)}")
        logging.info(f"Evaluation session completed - {len(results)} new results")

        # Show final statistics
        checkpoint_dir = config.output_dir / 'checkpoints'
        if checkpoint_dir.exists():
            checkpoint_mgr = CheckpointManager(checkpoint_dir)
            stats = checkpoint_mgr.get_statistics()
            print("\nOverall Statistics:")
            print(f"  Total Questions: {stats.get('total_questions', 0)}")
            print(f"  Successfully Evaluated: {stats.get('total_successful', 0)}")
            print(f"  Failed: {stats.get('total_failed', 0)}")
            print(f"  Pending: {stats.get('total_pending', 0)}")
            print(f"  Success Rate: {stats.get('completion_rate', '0%')}")

            logging.info(f"Final statistics - Total: {stats.get('total_questions', 0)}, "
                        f"Successful: {stats.get('total_successful', 0)}, "
                        f"Failed: {stats.get('total_failed', 0)}, "
                        f"Success rate: {stats.get('completion_rate', '0%')}")

    except Exception as e:
        error_msg = str(e)
        logging.error(f"Evaluation session failed: {error_msg}")
        print(f"\nERROR: Evaluation failed - {error_msg}")
        print(f"Check the log file for details: {log_file}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())