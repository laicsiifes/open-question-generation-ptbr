import sqlite3
import json
import csv
import threading
import re
from pathlib import Path
from typing import Dict, List, Any, Literal, Optional
from datetime import datetime
from contextlib import contextmanager
import logging
import time

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Pydantic models for strong typing and validation
class QuestionState(BaseModel):
    """Model for tracking question evaluation state."""
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    dataset: str = Field(..., min_length=1, description="Dataset name")
    model: str = Field(..., min_length=1, description="Model name")
    scenario: str = Field(..., min_length=1, description="Scenario/task type")
    question_id: str = Field(..., min_length=1, description="Question identifier")
    status: Literal["pending", "successful", "failed"] = Field(..., description="Processing status")
    retry_count: int = Field(default=0, ge=0, le=10, description="Number of retry attempts")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")

    @field_validator('retry_count')
    @classmethod
    def validate_retry_count(cls, v: int) -> int:
        """Validate retry count is non-negative and reasonable."""
        if v < 0:
            raise ValueError("Retry count cannot be negative")
        if v > 10:
            raise ValueError("Retry count cannot exceed 10")
        return v


class SuccessfulResult(BaseModel):
    """Model for successful evaluation results."""
    model_config = ConfigDict(str_strip_whitespace=True)

    dataset: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    scenario: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    result: Dict[str, Any] = Field(..., description="Evaluation result data")
    timestamp: datetime = Field(default_factory=datetime.now)


class FailedResult(BaseModel):
    """Model for failed evaluation results."""
    model_config = ConfigDict(str_strip_whitespace=True)

    dataset: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    scenario: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    error: str = Field(..., min_length=1, description="Error message")
    question_data: Dict[str, Any] = Field(..., description="Original question data")
    timestamp: datetime = Field(default_factory=datetime.now)


class CheckpointStatistics(BaseModel):
    """Model for checkpoint statistics."""
    model_config = ConfigDict(frozen=True)

    dataset: Optional[str] = None
    model: Optional[str] = None
    scenario: Optional[str] = None
    total: int = Field(ge=0)
    successful: int = Field(ge=0)
    failed: int = Field(ge=0)
    pending: int = Field(ge=0)
    completion_rate: str = Field(..., description="Completion percentage")

    @field_validator('completion_rate')
    @classmethod
    def validate_completion_rate(cls, v: str) -> str:
        """Validate completion rate format."""
        if not v.endswith('%'):
            raise ValueError("Completion rate must end with %")
        return v


class CheckpointManager:
    """SQLite-based checkpoint manager for evaluation progress tracking.

    Uses batched operations for optimal performance with SQLite database storage.
    Provides thread-safe access and automatic migration from legacy JSON files.
    """

    def __init__(self, checkpoint_dir: Path, batch_size: int = 100, save_interval: int = 10):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory for checkpoint storage
            batch_size: Number of operations to batch before flushing
            save_interval: Time interval (seconds) to force flush buffers
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # SQLite database file
        self.db_path = self.checkpoint_dir / "checkpoints.db"

        # Batch settings for optimal performance
        self.batch_size = batch_size
        self.save_interval = save_interval

        # Thread safety
        self._lock = threading.RLock()

        # In-memory buffers for batching
        self._state_buffer: List[QuestionState] = []
        self._successful_buffer: List[SuccessfulResult] = []
        self._failed_buffer: List[FailedResult] = []
        self._last_save_time = time.time()

        # Initialize database
        self._init_database()

        # Migrate from JSON files if they exist
        self._migrate_from_json_if_needed()

    @classmethod
    def create(cls, checkpoint_dir: Path) -> "CheckpointManager":
        """Create a CheckpointManager with optimized default settings.

        Args:
            checkpoint_dir: Directory for checkpoint storage

        Returns:
            Configured CheckpointManager instance
        """
        return cls(checkpoint_dir=checkpoint_dir, batch_size=100, save_interval=10)

    @contextmanager
    def _get_db_connection(self):
        """Get a thread-safe database connection with proper error handling."""
        conn = None
        try:
            conn = sqlite3.connect(
                self.db_path,
                timeout=30.0,  # 30 second timeout
                check_same_thread=False
            )
            conn.execute("PRAGMA journal_mode=WAL")  # Enable WAL mode for better concurrency
            conn.execute("PRAGMA synchronous=NORMAL")  # Balance safety and performance
            conn.execute("PRAGMA foreign_keys=ON")  # Enable foreign key constraints
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            logging.error(f"Database error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def _init_database(self) -> None:
        """Initialize the SQLite database with proper schema and indexes."""
        with self._get_db_connection() as conn:
            cursor = conn.cursor()

            # Create question_states table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS question_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset TEXT NOT NULL,
                    model TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'successful', 'failed')),
                    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(dataset, model, scenario, question_id)
                )
            """)

            # Add retry_count column to existing tables (migration)
            try:
                cursor.execute("ALTER TABLE question_states ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")
                logging.info("Added retry_count column to question_states table")
            except sqlite3.OperationalError:
                # Column already exists, skip
                pass

            # Create successful_results table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS successful_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset TEXT NOT NULL,
                    model TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(dataset, model, scenario, question_id)
                )
            """)

            # Create failed_results table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS failed_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset TEXT NOT NULL,
                    model TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    error TEXT NOT NULL,
                    question_data_json TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(dataset, model, scenario, question_id)
                )
            """)

            # Create indexes for performance
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_question_states_lookup ON question_states(dataset, model, scenario)",
                "CREATE INDEX IF NOT EXISTS idx_question_states_status ON question_states(status)",
                "CREATE INDEX IF NOT EXISTS idx_successful_results_lookup ON successful_results(dataset, model, scenario)",
                "CREATE INDEX IF NOT EXISTS idx_failed_results_lookup ON failed_results(dataset, model, scenario)",
                "CREATE INDEX IF NOT EXISTS idx_question_states_question_id ON question_states(question_id)",
                "CREATE INDEX IF NOT EXISTS idx_successful_results_question_id ON successful_results(question_id)",
                "CREATE INDEX IF NOT EXISTS idx_failed_results_question_id ON failed_results(question_id)"
            ]

            for index_sql in indexes:
                cursor.execute(index_sql)

            # Create trigger to update updated_at timestamp
            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS update_question_states_timestamp
                AFTER UPDATE ON question_states
                FOR EACH ROW
                BEGIN
                    UPDATE question_states
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE id = NEW.id;
                END
            """)

            conn.commit()
            logging.debug(f"Initialized SQLite database at {self.db_path}")

    def _should_flush(self) -> bool:
        """Check if buffers should be flushed to disk."""
        return (
            len(self._successful_buffer) >= self.batch_size or
            len(self._failed_buffer) >= self.batch_size or
            len(self._state_buffer) >= self.batch_size or
            (time.time() - self._last_save_time) >= self.save_interval
        )

    def _flush_buffers(self) -> None:
        """Flush all pending changes to disk using transactions."""
        with self._lock:
            if not (self._state_buffer or self._successful_buffer or self._failed_buffer):
                return

            with self._get_db_connection() as conn:
                cursor = conn.cursor()

                try:
                    # Flush state changes (batch insert)
                    if self._state_buffer:
                        cursor.executemany("""
                            INSERT OR REPLACE INTO question_states
                            (dataset, model, scenario, question_id, status, retry_count, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """, [
                            (state.dataset, state.model, state.scenario,
                             state.question_id, state.status, state.retry_count,
                             state.created_at.isoformat(), state.updated_at.isoformat())
                            for state in self._state_buffer
                        ])
                        self._state_buffer.clear()

                    # Flush successful results (batch insert)
                    if self._successful_buffer:
                        cursor.executemany("""
                            INSERT OR REPLACE INTO successful_results
                            (dataset, model, scenario, question_id, result_json, timestamp)
                            VALUES (?, ?, ?, ?, ?, ?)
                        """, [
                            (result.dataset, result.model, result.scenario,
                             result.question_id, json.dumps(result.result, ensure_ascii=False),
                             result.timestamp.isoformat())
                            for result in self._successful_buffer
                        ])
                        self._successful_buffer.clear()

                    # Flush failed results (batch insert)
                    if self._failed_buffer:
                        cursor.executemany("""
                            INSERT OR REPLACE INTO failed_results
                            (dataset, model, scenario, question_id, error, question_data_json, timestamp)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, [
                            (result.dataset, result.model, result.scenario,
                             result.question_id, result.error,
                             json.dumps(result.question_data, ensure_ascii=False),
                             result.timestamp.isoformat())
                            for result in self._failed_buffer
                        ])
                        self._failed_buffer.clear()

                    # Clean up failed results that became successful
                    self._cleanup_failed_results(cursor)

                    conn.commit()
                    self._last_save_time = time.time()
                    logging.debug("Flushed checkpoint buffers to SQLite database")

                except Exception as e:
                    conn.rollback()
                    logging.error(f"Error flushing buffers: {e}")
                    raise

    def _cleanup_failed_results(self, cursor: sqlite3.Cursor) -> None:
        """Remove failed results that have corresponding successful results."""
        cursor.execute("""
            DELETE FROM failed_results
            WHERE (dataset, model, scenario, question_id) IN (
                SELECT s.dataset, s.model, s.scenario, s.question_id
                FROM successful_results s
            )
        """)

    def get_retry_count(self, dataset: str, model: str, scenario: str, question_id: str) -> int:
        """Get the current retry count for a specific question.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            question_id: Question identifier

        Returns:
            Current retry count (0 if question doesn't exist)
        """
        qid_str = str(question_id)

        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT retry_count FROM question_states
                WHERE dataset = ? AND model = ? AND scenario = ? AND question_id = ?
            """, (dataset, model, scenario, qid_str))

            row = cursor.fetchone()
            return row[0] if row else 0

    def increment_retry_count(self, dataset: str, model: str, scenario: str, question_id: str) -> int:
        """Increment retry count for a specific question.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            question_id: Question identifier

        Returns:
            New retry count after increment
        """
        qid_str = str(question_id)

        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            try:
                # Update retry count and return new value
                cursor.execute("""
                    UPDATE question_states
                    SET retry_count = retry_count + 1
                    WHERE dataset = ? AND model = ? AND scenario = ? AND question_id = ?
                """, (dataset, model, scenario, qid_str))

                # Get the new retry count
                cursor.execute("""
                    SELECT retry_count FROM question_states
                    WHERE dataset = ? AND model = ? AND scenario = ? AND question_id = ?
                """, (dataset, model, scenario, qid_str))

                row = cursor.fetchone()
                new_count = row[0] if row else 0

                conn.commit()
                return new_count

            except Exception as e:
                conn.rollback()
                logging.error(f"Error incrementing retry count: {e}")
                raise

    def _create_zero_score_result(self) -> Dict[str, Any]:
        """Create a result dictionary with all evaluation scores set to 0.

        This is used when a question reaches maximum retry attempts.

        Returns:
            Dict with all evaluation metrics set to 0
        """
        return {
            'fluency': 0.0,
            'coherence': 0.0,
            'correctness': 0.0,
            'completeness': 0.0,
            'relevance': 0.0,
            'answerability': 0.0,
            'grammatical_correctness': 0.0,
            'retry_exhausted': True,
            'max_retries_reached': True
        }

    def _is_credit_failure(self, error: str) -> bool:
        """Detect if an error is related to credit/payment failures.

        Credit failures should not count towards retry limits as they indicate
        insufficient credits rather than actual processing errors.

        Args:
            error: Error message to analyze

        Returns:
            True if the error is credit-related, False otherwise
        """
        if not error:
            return False

        # Check for HTTP 402 status code (Payment Required)
        return "status_code: 402" in error
    
    def load_state(self, dataset: str, model: str, scenario: str) -> Dict[str, str]:
        """Load the state for a specific dataset-model-scenario combination.

        Returns:
            Dict with question_id as keys and status ('pending', 'successful', 'failed') as values
        """
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT question_id, status
                FROM question_states
                WHERE dataset = ? AND model = ? AND scenario = ?
            """, (dataset, model, scenario))

            state = {}
            rows = cursor.fetchall()
            for question_id, status in rows:
                state[question_id] = status

            if state:
                successful = sum(1 for s in state.values() if s == 'successful')
                failed = sum(1 for s in state.values() if s == 'failed')
                pending = sum(1 for s in state.values() if s == 'pending')
                logging.debug(f"Loaded state for {dataset}/{model}/{scenario}: "
                            f"{successful} successful, {failed} failed, {pending} pending")

            return state
    
    def save_state(self, dataset: str, model: str, scenario: str, state: Dict[str, str]) -> None:
        """Save the state for a specific dataset-model-scenario combination (batched)."""
        # Add states to buffer for batch processing
        for question_id, status in state.items():
            question_state = QuestionState(
                dataset=dataset,
                model=model,
                scenario=scenario,
                question_id=str(question_id),
                status=status  # type: ignore  # Pydantic will validate
            )
            self._state_buffer.append(question_state)

        if self._should_flush():
            self._flush_buffers()

    
    def initialize_questions(self, dataset: str, model: str, scenario: str,
                           question_ids: List[str]) -> Dict[str, str]:
        """Initialize state for a set of questions.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            question_ids: List of question IDs to process

        Returns:
            State dict with all questions marked as 'pending' (or existing state)
        """
        # Load existing state
        state = self.load_state(dataset, model, scenario)

        # Initialize new questions as pending (don't override existing)
        # Always convert IDs to strings for consistency
        for qid in question_ids:
            qid_str = str(qid)
            if qid_str not in state:
                state[qid_str] = 'pending'

        # Save updated state
        self.save_state(dataset, model, scenario, state)

        return state
    
    def mark_successful(self, dataset: str, model: str, scenario: str,
                       question_id: str, result: Dict[str, Any]) -> None:
        """Mark a question as successfully evaluated and save the result."""
        qid_str = str(question_id)

        # Check if this was previously failed (retry success)
        current_state = self.load_state(dataset, model, scenario)
        was_failed = current_state.get(qid_str) == 'failed'

        # Create models for type safety
        question_state = QuestionState(
            dataset=dataset,
            model=model,
            scenario=scenario,
            question_id=qid_str,
            status='successful'
        )

        successful_result = SuccessfulResult(
            dataset=dataset,
            model=model,
            scenario=scenario,
            question_id=qid_str,
            result=result
        )

        # Use batched operations for optimal performance
        self._state_buffer.append(question_state)
        self._successful_buffer.append(successful_result)

        if self._should_flush():
            self._flush_buffers()

        # Log the result
        if was_failed:
            logging.debug(f"[{dataset}/{model}/{scenario}] Question {question_id} retry successful (was failed)")
        else:
            logging.debug(f"[{dataset}/{model}/{scenario}] Question {question_id} marked as successful")
    
    def mark_failed(self, dataset: str, model: str, scenario: str,
                   question_id: str, error: str, question_data: Dict[str, Any]) -> None:
        """Mark a question as failed and implement retry logic.

        Credit failures (status_code: 402) do not increment retry count.
        When retry_count >= 3, marks the question as "successful" but with all evaluation scores set to 0.
        Otherwise, increments retry count and keeps status as failed.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            question_id: Question identifier
            error: Error message
            question_data: Original question data
        """
        qid_str = str(question_id)

        # Get current retry count and conditionally increment (skip for credit failures)
        current_retry_count = self.get_retry_count(dataset, model, scenario, qid_str)
        new_retry_count = current_retry_count if self._is_credit_failure(error) else current_retry_count + 1

        # Check if we've reached maximum retries (3 attempts)
        if new_retry_count >= 3:
            # Mark as successful with zero scores after max retries
            zero_score_result = self._create_zero_score_result()

            # Add error information to the result for tracking
            zero_score_result.update({
                'final_error': error,
                'total_retry_attempts': new_retry_count,
                'question_data': question_data
            })

            # Create question state as successful with final retry count
            question_state = QuestionState(
                dataset=dataset,
                model=model,
                scenario=scenario,
                question_id=qid_str,
                status='successful',
                retry_count=new_retry_count
            )

            successful_result = SuccessfulResult(
                dataset=dataset,
                model=model,
                scenario=scenario,
                question_id=qid_str,
                result=zero_score_result
            )

            # Use batched operations for optimal performance
            self._state_buffer.append(question_state)
            self._successful_buffer.append(successful_result)

            logging.warning(f"[{dataset}/{model}/{scenario}] Question {question_id} marked as successful "
                          f"with zero scores after {new_retry_count} failed attempts: {error}")
        else:
            # Still within retry limit, mark as failed and increment retry count
            question_state = QuestionState(
                dataset=dataset,
                model=model,
                scenario=scenario,
                question_id=qid_str,
                status='failed',
                retry_count=new_retry_count
            )

            failed_result = FailedResult(
                dataset=dataset,
                model=model,
                scenario=scenario,
                question_id=qid_str,
                error=error,
                question_data=question_data
            )

            # Use batched operations for optimal performance
            self._state_buffer.append(question_state)
            self._failed_buffer.append(failed_result)

            failure_type = "credit failure - retry count unchanged" if self._is_credit_failure(error) else f"retry {new_retry_count}/3"
            logging.warning(f"[{dataset}/{model}/{scenario}] Question {question_id} marked as failed "
                          f"({failure_type}): {error}")

        if self._should_flush():
            self._flush_buffers()
    
    def should_process_question(self, dataset: str, model: str, scenario: str,
                               question_id: str, retry_failed: bool = False) -> bool:
        """Check if a question should be processed.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            question_id: Question ID (can be string or int)
            retry_failed: If True, also process failed questions

        Returns:
            True if question should be processed, False if already successful
        """
        qid_str = str(question_id)

        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT status FROM question_states
                WHERE dataset = ? AND model = ? AND scenario = ? AND question_id = ?
            """, (dataset, model, scenario, qid_str))

            row = cursor.fetchone()
            if not row:
                return True  # New question

            status = row[0]
            if status == 'successful':
                return False  # Already done
            elif status == 'failed':
                return retry_failed  # Process only if retrying failures
            else:  # pending
                return True
    
    def get_pending_questions(self, dataset: str, model: str, scenario: str,
                            all_questions: List[Dict[str, Any]], retry_failed: bool = False) -> List[Dict[str, Any]]:
        """Get list of questions that need to be processed.

        Args:
            dataset: Dataset name
            model: Model name
            scenario: Scenario/task type
            all_questions: List of all question dictionaries
            retry_failed: If True, include failed questions for retry

        Returns:
            Filtered list of questions to process
        """
        state = self.load_state(dataset, model, scenario)

        pending = []
        for question in all_questions:
            qid = question.get('id', str(hash(str(question))))
            qid_str = str(qid)

            if qid_str not in state or state[qid_str] == 'pending':
                pending.append(question)
            elif retry_failed and state[qid_str] == 'failed':
                pending.append(question)

        return pending
    
    def get_statistics(self, dataset: str = None, model: str = None, scenario: str = None) -> Dict[str, Any]:
        """Get checkpoint statistics.

        If all params are None, returns global stats.
        If params are provided, returns stats for that specific combination.
        """
        with self._get_db_connection() as conn:
            cursor = conn.cursor()

            if dataset and model and scenario:
                # Stats for specific combination
                cursor.execute("""
                    SELECT status, COUNT(*) as count
                    FROM question_states
                    WHERE dataset = ? AND model = ? AND scenario = ?
                    GROUP BY status
                """, (dataset, model, scenario))

                stats = {'successful': 0, 'failed': 0, 'pending': 0}
                total = 0

                for status, count in cursor.fetchall():
                    stats[status] = count
                    total += count

                completion_rate = f"{(stats['successful']/total*100):.1f}%" if total > 0 else "0%"

                return {
                    'dataset': dataset,
                    'model': model,
                    'scenario': scenario,
                    'total': total,
                    'successful': stats['successful'],
                    'failed': stats['failed'],
                    'pending': stats['pending'],
                    'completion_rate': completion_rate
                }
            else:
                # Global stats
                cursor.execute("""
                    SELECT status, COUNT(*) as count
                    FROM question_states
                    GROUP BY status
                """)

                stats = {'successful': 0, 'failed': 0, 'pending': 0}
                total = 0

                for status, count in cursor.fetchall():
                    stats[status] = count
                    total += count

                # Count unique combinations for "files" equivalent
                cursor.execute("""
                    SELECT COUNT(DISTINCT(dataset || '|' || model || '|' || scenario))
                    FROM question_states
                """)
                total_files = cursor.fetchone()[0]

                completion_rate = f"{(stats['successful']/total*100):.1f}%" if total > 0 else "0%"

                return {
                    'total_files': total_files,
                    'total_questions': total,
                    'total_successful': stats['successful'],
                    'total_failed': stats['failed'],
                    'total_pending': stats['pending'],
                    'completion_rate': completion_rate
                }
    
    def load_successful_results(self) -> List[Dict[str, Any]]:
        """Load all successful results."""
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT dataset, model, scenario, question_id, result_json, timestamp
                FROM successful_results
                ORDER BY timestamp
            """)

            results = []
            for dataset, model, scenario, question_id, result_json, timestamp in cursor.fetchall():
                result_dict = {
                    'dataset': dataset,
                    'model': model,
                    'scenario': scenario,
                    'question_id': question_id,
                    'timestamp': timestamp,
                    # Support legacy field names for backward compatibility
                    'dataset_name': dataset,
                    'model_name': model
                }
                # Parse the stored JSON result
                try:
                    parsed_result = json.loads(result_json)
                    result_dict.update(parsed_result)
                except json.JSONDecodeError as e:
                    logging.warning(f"Failed to parse result JSON for {dataset}/{model}/{scenario}/{question_id}: {e}")
                    result_dict['result'] = result_json

                results.append(result_dict)

            return results

    def load_failed_results(self) -> List[Dict[str, Any]]:
        """Load all failed results."""
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT dataset, model, scenario, question_id, error, question_data_json, timestamp
                FROM failed_results
                ORDER BY timestamp
            """)

            results = []
            for dataset, model, scenario, question_id, error, question_data_json, timestamp in cursor.fetchall():
                try:
                    question_data = json.loads(question_data_json)
                except json.JSONDecodeError as e:
                    logging.warning(f"Failed to parse question data JSON for {dataset}/{model}/{scenario}/{question_id}: {e}")
                    question_data = {}

                results.append({
                    'dataset': dataset,
                    'model': model,
                    'scenario': scenario,
                    'question_id': question_id,
                    'error': error,
                    'question_data': question_data,
                    'timestamp': timestamp
                })

            return results
    
    def clear_checkpoint(self, dataset: str, model: str, scenario: str) -> None:
        """Clear checkpoint for a specific dataset-model-scenario combination."""
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            try:
                # Clear states
                cursor.execute("""
                    DELETE FROM question_states
                    WHERE dataset = ? AND model = ? AND scenario = ?
                """, (dataset, model, scenario))

                # Clear successful results
                cursor.execute("""
                    DELETE FROM successful_results
                    WHERE dataset = ? AND model = ? AND scenario = ?
                """, (dataset, model, scenario))

                # Clear failed results
                cursor.execute("""
                    DELETE FROM failed_results
                    WHERE dataset = ? AND model = ? AND scenario = ?
                """, (dataset, model, scenario))

                conn.commit()
                logging.info(f"Cleared checkpoint for {dataset}/{model}/{scenario}")
            except Exception as e:
                conn.rollback()
                logging.error(f"Error clearing checkpoint: {e}")
                raise

    def export_to_csv(self, output_path: Path, table: Literal["states", "successful", "failed"] = "states") -> None:
        """Export results to CSV format.

        Args:
            output_path: Path to write the CSV file
            table: Which table to export ('states', 'successful', or 'failed')
        """
        with self._get_db_connection() as conn:
            cursor = conn.cursor()

            if table == "states":
                cursor.execute("""
                    SELECT dataset, model, scenario, question_id, status, retry_count, created_at, updated_at
                    FROM question_states
                    ORDER BY dataset, model, scenario, question_id
                """)
                headers = ["dataset", "model", "scenario", "question_id", "status", "retry_count", "created_at", "updated_at"]

            elif table == "successful":
                cursor.execute("""
                    SELECT dataset, model, scenario, question_id, result_json, timestamp
                    FROM successful_results
                    ORDER BY timestamp
                """)
                headers = ["dataset", "model", "scenario", "question_id", "result_json", "timestamp"]

            elif table == "failed":
                cursor.execute("""
                    SELECT dataset, model, scenario, question_id, error, question_data_json, timestamp
                    FROM failed_results
                    ORDER BY timestamp
                """)
                headers = ["dataset", "model", "scenario", "question_id", "error", "question_data_json", "timestamp"]

            else:
                raise ValueError(f"Unknown table: {table}")

            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
                writer.writerows(cursor.fetchall())

            logging.info(f"Exported {table} table to {output_path}")

    def export_to_json(self, output_path: Path, table: Literal["states", "successful", "failed", "all"] = "all") -> None:
        """Export results to JSON format.

        Args:
            output_path: Path to write the JSON file (or directory if table="all")
            table: Which table to export ('states', 'successful', 'failed', or 'all')
        """
        if table == "all":
            # Export all tables to separate JSON files in a directory
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)

            self._export_states_to_json(output_dir / "states.json")
            self._export_successful_to_json(output_dir / "successful_results.json")
            self._export_failed_to_json(output_dir / "failed_results.json")

            logging.info(f"Exported all tables to JSON files in {output_dir}")
        elif table == "states":
            self._export_states_to_json(output_path)
        elif table == "successful":
            self._export_successful_to_json(output_path)
        elif table == "failed":
            self._export_failed_to_json(output_path)
        else:
            raise ValueError(f"Unknown table: {table}")

    def _export_states_to_json(self, output_path: Path) -> None:
        """Export question states to JSON file."""
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT dataset, model, scenario, question_id, status, retry_count, created_at, updated_at
                FROM question_states
                ORDER BY dataset, model, scenario, question_id
            """)

            states = []
            for dataset, model, scenario, question_id, status, retry_count, created_at, updated_at in cursor.fetchall():
                states.append({
                    'dataset': dataset,
                    'model': model,
                    'scenario': scenario,
                    'question_id': question_id,
                    'status': status,
                    'retry_count': retry_count,
                    'created_at': created_at,
                    'updated_at': updated_at
                })

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(states, f, indent=2, ensure_ascii=False)

            logging.info(f"Exported {len(states)} states to {output_path}")

    def _export_successful_to_json(self, output_path: Path) -> None:
        """Export successful results to JSON file."""
        results = self.load_successful_results()

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logging.info(f"Exported {len(results)} successful results to {output_path}")

    def _export_failed_to_json(self, output_path: Path) -> None:
        """Export failed results to JSON file."""
        results = self.load_failed_results()

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logging.info(f"Exported {len(results)} failed results to {output_path}")

    def export_all_to_single_json(self, output_path: Path) -> None:
        """Export all data from the database to a single JSON file.

        Args:
            output_path: Path to write the combined JSON file
        """
        with self._get_db_connection() as conn:
            cursor = conn.cursor()

            # Get all states
            cursor.execute("""
                SELECT dataset, model, scenario, question_id, status, retry_count, created_at, updated_at
                FROM question_states
                ORDER BY dataset, model, scenario, question_id
            """)

            states = []
            for dataset, model, scenario, question_id, status, retry_count, created_at, updated_at in cursor.fetchall():
                states.append({
                    'dataset': dataset,
                    'model': model,
                    'scenario': scenario,
                    'question_id': question_id,
                    'status': status,
                    'retry_count': retry_count,
                    'created_at': created_at,
                    'updated_at': updated_at
                })

            # Get successful results
            successful_results = self.load_successful_results()

            # Get failed results
            failed_results = self.load_failed_results()

            # Combine all data
            all_data = {
                'metadata': {
                    'export_timestamp': datetime.now().isoformat(),
                    'total_states': len(states),
                    'total_successful': len(successful_results),
                    'total_failed': len(failed_results)
                },
                'states': states,
                'successful_results': successful_results,
                'failed_results': failed_results
            }

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(all_data, f, indent=2, ensure_ascii=False)

            logging.info(f"Exported all data to {output_path}: "
                        f"{len(states)} states, {len(successful_results)} successful, "
                        f"{len(failed_results)} failed")

    def _migrate_from_json_if_needed(self) -> None:
        """Migrate data from existing JSON files if they exist."""
        # Check if we already have data in the database
        with self._get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM question_states")
            if cursor.fetchone()[0] > 0:
                return  # Database already has data, skip migration

        # Look for JSON checkpoint files
        json_files = list(self.checkpoint_dir.glob("checkpoint_*.json"))
        successful_json = self.checkpoint_dir / "results_successful.json"
        failed_json = self.checkpoint_dir / "results_failed.json"

        if not json_files and not successful_json.exists() and not failed_json.exists():
            return  # No JSON files to migrate

        logging.info(f"Migrating from {len(json_files)} JSON checkpoint files...")

        with self._get_db_connection() as conn:
            cursor = conn.cursor()

            try:
                # Migrate checkpoint files
                for json_file in json_files:
                    try:
                        # Parse filename to extract dataset, model, scenario
                        name = json_file.stem  # Remove .json extension
                        if name.startswith("checkpoint_"):
                            parts = name[11:].split("_")  # Remove "checkpoint_" prefix
                            if len(parts) >= 3:
                                dataset, model, scenario = parts[0], parts[1], "_".join(parts[2:])

                                with open(json_file, 'r', encoding='utf-8') as f:
                                    state = json.load(f)

                                for question_id, status in state.items():
                                    cursor.execute("""
                                        INSERT OR IGNORE INTO question_states
                                        (dataset, model, scenario, question_id, status)
                                        VALUES (?, ?, ?, ?, ?)
                                    """, (dataset, model, scenario, str(question_id), status))

                    except (json.JSONDecodeError, ValueError) as e:
                        logging.warning(f"Failed to migrate {json_file}: {e}")
                        continue

                # Migrate successful results
                if successful_json.exists():
                    try:
                        with open(successful_json, 'r', encoding='utf-8') as f:
                            results = json.load(f)

                        for result in results:
                            dataset = result.get('dataset_name', result.get('dataset'))
                            model = result.get('model_name', result.get('model'))
                            scenario = result.get('scenario')
                            question_id = result.get('question_id')

                            if dataset and model and scenario and question_id:
                                # Extract result data (remove metadata fields)
                                metadata_fields = {'dataset', 'model', 'scenario', 'question_id',
                                                 'dataset_name', 'model_name', 'timestamp'}
                                result_data = {k: v for k, v in result.items() if k not in metadata_fields}

                                cursor.execute("""
                                    INSERT OR IGNORE INTO successful_results
                                    (dataset, model, scenario, question_id, result_json, timestamp)
                                    VALUES (?, ?, ?, ?, ?, ?)
                                """, (
                                    dataset, model, scenario, str(question_id),
                                    json.dumps(result_data, ensure_ascii=False),
                                    result.get('timestamp', datetime.now().isoformat())
                                ))

                    except (json.JSONDecodeError, ValueError) as e:
                        logging.warning(f"Failed to migrate successful results: {e}")

                # Migrate failed results
                if failed_json.exists():
                    try:
                        with open(failed_json, 'r', encoding='utf-8') as f:
                            results = json.load(f)

                        for result in results:
                            dataset = result.get('dataset')
                            model = result.get('model')
                            scenario = result.get('scenario')
                            question_id = result.get('question_id')
                            error = result.get('error', '')
                            question_data = result.get('question_data', {})

                            if dataset and model and scenario and question_id:
                                cursor.execute("""
                                    INSERT OR IGNORE INTO failed_results
                                    (dataset, model, scenario, question_id, error, question_data_json, timestamp)
                                    VALUES (?, ?, ?, ?, ?, ?, ?)
                                """, (
                                    dataset, model, scenario, str(question_id), error,
                                    json.dumps(question_data, ensure_ascii=False),
                                    result.get('timestamp', datetime.now().isoformat())
                                ))

                    except (json.JSONDecodeError, ValueError) as e:
                        logging.warning(f"Failed to migrate failed results: {e}")

                conn.commit()
                logging.info("Successfully migrated data from JSON files to SQLite")

            except Exception as e:
                conn.rollback()
                logging.error(f"Error during migration: {e}")
                raise

    def force_flush(self) -> None:
        """Force flush all pending changes to disk (useful for shutdown)."""
        self._flush_buffers()
        logging.debug("Force flushed all checkpoint buffers to SQLite database")

    def __del__(self) -> None:
        """Ensure buffers are flushed when object is destroyed."""
        try:
            buffer_sizes = [
                len(getattr(self, '_successful_buffer', [])),
                len(getattr(self, '_failed_buffer', [])),
                len(getattr(self, '_state_buffer', []))
            ]

            if any(buffer_sizes):
                logging.warning(f"CheckpointManager destroyed with unflushed buffers: "
                              f"{buffer_sizes[0]} successful, {buffer_sizes[1]} failed, {buffer_sizes[2]} state changes")
                # Try to flush buffers before destruction
                if hasattr(self, '_flush_buffers'):
                    self._flush_buffers()
        except Exception:
            pass  # Don't raise exceptions during cleanup