# Evaluation Agents System

A comprehensive question/answer evaluation framework using AI agents with SQLite-based checkpointing, retry strategies, and export functionality.

## Overview

This system evaluates automatically generated questions and answers using multiple linguistic criteria through OpenAI GPT-4o-mini agents. It features robust checkpoint management, intelligent retry strategies, and comprehensive data export capabilities.

### Key Features

- **Multi-criteria Evaluation**: Assesses questions and answers across 7 different linguistic criteria
- **SQLite Checkpointing**: Persistent progress tracking with batched operations and thread safety
- **Intelligent Retry Strategy**: 3-attempt limit with credit failure exemption
- **Export Functionality**: CSV/JSON export with flexible table selection
- **Pydantic Validation**: Strong typing and data validation throughout
- **Concurrent Processing**: Configurable batch sizes for optimal performance
- **Resume Capability**: Continue from interruptions without losing progress

## Installation and Setup

### Requirements

- Python 3.10+
- OpenRouter API Key with GPT-4o-mini access
- Dependencies: `pydantic`, `pydantic-ai`, `pandas`, `tqdm`, `python-dotenv`

### Environment Setup

1. Create a `.env` file in your project root:

```bash
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

2. Install dependencies:

```bash
pip install pydantic pydantic-ai pandas tqdm python-dotenv
```

## Usage Examples

### Basic Evaluation

```bash
# Evaluate all datasets and models
python agents.py \
  --results-dir /path/to/model/predictions \
  --output-dir /path/to/output \
  --batch-size 10

# Evaluate specific dataset
python agents.py \
  --results-dir /path/to/predictions \
  --output-dir /path/to/output \
  --dataset squad_pt_v2

# Test mode (3 questions only)
python agents.py \
  --results-dir /path/to/predictions \
  --output-dir /path/to/output \
  --test
```

### Resume and Retry Operations

```bash
# Resume from checkpoint
python agents.py \
  --results-dir /path/to/predictions \
  --output-dir /path/to/output \
  --resume

# Retry failed questions
python agents.py \
  --results-dir /path/to/predictions \
  --output-dir /path/to/output \
  --retry-failed
```

### Export Operations

```bash
# Export all data to JSON
python agents.py --export-only \
  --format json \
  --table all \
  --output results.json

# Export successful results to CSV
python agents.py --export-only \
  --format csv \
  --table successful \
  --output successful.csv

# Export from specific checkpoint directory
python agents.py --export-only \
  --format json \
  --checkpoint-dir /path/to/checkpoints \
  --output data.json
```

### Statistics

```bash
# Show checkpoint statistics
python agents.py --show-stats

# Show stats for specific output directory
python agents.py --show-stats --output-dir /path/to/output
```

## Evaluation Criteria

The system evaluates content across seven criteria:

### Question Evaluation
1. **Fluência (Fluency)**: Natural flow and readability in Brazilian Portuguese
2. **Correção Gramatical (Grammatical Correctness)**: Grammar, syntax, and orthographic correctness
3. **Coerência (Coherence)**: Logical consistency and contextual relevance
4. **Respondabilidade (Answerability)**: Whether the question can be answered from the given context

### Answer Evaluation (when applicable)
5. **Correção da Resposta (Answer Correctness)**: Factual accuracy based on context
6. **Relevância da Resposta (Answer Relevance)**: Direct correspondence to the question
7. **Completude da Resposta (Answer Completeness)**: Inclusion of all necessary information

Each criterion is scored on a 1-5 scale with detailed explanations.

## Retry Strategy

### Automatic Retry Logic

- **Maximum Attempts**: 3 attempts per question
- **Credit Failure Exemption**: HTTP 402 errors don't count toward retry limit
- **Zero Score Assignment**: Questions exceeding retry limit receive score 1 for all criteria
- **State Preservation**: Failed questions maintain their attempt count between sessions

### Retry Behavior

```python
# Credit failures (HTTP 402) - retry count unchanged
if "status_code: 402" in error:
    # Don't increment retry_count
    # Allow unlimited retries for credit issues

# Other failures - increment retry count
else:
    retry_count += 1
    if retry_count >= 3:
        # Mark as "successful" with score 1 for all criteria
        # Stop further retry attempts
```

## Database Schema

The SQLite checkpoint database contains three main tables:

### question_states
```sql
CREATE TABLE question_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    scenario TEXT NOT NULL,
    question_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'successful', 'failed')),
    retry_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(dataset, model, scenario, question_id)
);
```

### successful_results
```sql
CREATE TABLE successful_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    scenario TEXT NOT NULL,
    question_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(dataset, model, scenario, question_id)
);
```

### failed_results
```sql
CREATE TABLE failed_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    scenario TEXT NOT NULL,
    question_id TEXT NOT NULL,
    error TEXT NOT NULL,
    question_data_json TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(dataset, model, scenario, question_id)
);
```

## Configuration Reference

### EvaluationConfig

Main configuration for evaluation operations:

```python
class EvaluationConfig(BaseModel):
    # Required paths
    results_dir: Path  # Directory containing model predictions
    output_dir: Path   # Directory for saving evaluations

    # Dataset filtering
    datasets: List[str] = ["fairytale_pt_br_qa", "pira", "squad_pt_v2"]
    task_types: List[str] = ["in_ctx_ans_out_question", "in_ctx_out_question", "in_ctx_out_question_answer"]
    specific_dataset: Optional[str] = None

    # Processing settings
    concurrent_batch_size: int = 10  # Questions per batch
    max_questions: Optional[int] = None  # Limit for testing

    # Checkpoint behavior
    resume: bool = False       # Resume from checkpoint
    retry_failed: bool = False # Retry failed questions

    # Testing
    test_mode: bool = False    # Process only 3 questions
```

### ExportConfig

Configuration for export-only operations:

```python
class ExportConfig(BaseModel):
    format: Literal["csv", "json"]  # Export format
    table: Literal["states", "successful", "failed", "all"] = "all"
    output_path: Path  # Output file/directory
    checkpoint_dir: Optional[Path] = None  # Source checkpoint directory
```

## CheckpointManager API

### Core Methods

```python
# Initialize questions for processing
checkpoint_manager.initialize_questions(dataset, model, scenario, question_ids)

# Mark question outcomes
checkpoint_manager.mark_successful(dataset, model, scenario, question_id, result)
checkpoint_manager.mark_failed(dataset, model, scenario, question_id, error, question_data)

# Check processing status
should_process = checkpoint_manager.should_process_question(
    dataset, model, scenario, question_id, retry_failed=False
)

# Get retry information
retry_count = checkpoint_manager.get_retry_count(dataset, model, scenario, question_id)

# Load results
successful_results = checkpoint_manager.load_successful_results()
failed_results = checkpoint_manager.load_failed_results()

# Export data
checkpoint_manager.export_to_csv(output_path, table="states")
checkpoint_manager.export_to_json(output_path, table="all")
```

### Batched Operations

The CheckpointManager uses batched operations for optimal SQLite performance:

- **Batch Size**: 100 operations (configurable)
- **Auto-flush**: Every 10 seconds or when batch is full
- **Manual Flush**: `checkpoint_manager.force_flush()`

## CLI Reference

### Core Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--results-dir` | Directory containing model predictions | Required |
| `--output-dir` | Directory for saving evaluations | Required |
| `--dataset` | Process specific dataset only | All datasets |
| `--batch-size` | Concurrent questions per batch | 10 |

### Operational Modes

| Argument | Description |
|----------|-------------|
| `--test` | Process only 3 questions for testing |
| `--resume` | Resume from checkpoint, skip completed |
| `--retry-failed` | Retry previously failed questions |
| `--show-stats` | Display checkpoint statistics and exit |

### Export Mode

| Argument | Description | Default |
|----------|-------------|---------|
| `--export-only` | Export mode (no evaluation) | - |
| `--format` | Export format (csv/json) | json |
| `--table` | Table to export (states/successful/failed/all) | all |
| `--output` | Output file/directory path | Required |
| `--checkpoint-dir` | Source checkpoint directory | Auto-detected |

### Directory Types

| Argument | Description | Default |
|----------|-------------|---------|
| `--dir-type` | Directory convention (ptt5/pretrained) | ptt5 (auto-detected) |

## Error Handling

### Credit Failure Handling

The system specially handles credit-related failures:

```python
def _is_credit_failure(error: str) -> bool:
    """Detect HTTP 402 Payment Required errors."""
    return "status_code: 402" in error

# Credit failures don't increment retry count
# Allows unlimited retries until credits are restored
```

### Content Moderation

OpenAI moderation flags are handled gracefully:

```python
# HTTP 403 with 'flagged' indicates content moderation
if 'status_code: 403' in error and 'flagged' in error:
    # Assign minimum scores (1) for all criteria
    # Mark as successful to avoid infinite retries
```

### Exception Recovery

- **Database Errors**: Automatic rollback and retry
- **Network Failures**: Exponential backoff with pydantic-ai
- **Validation Errors**: Detailed logging with question context
- **Graceful Shutdown**: Force flush buffers on exit

## Performance Considerations

### Optimization Features

- **Concurrent Processing**: Configurable batch sizes
- **SQLite WAL Mode**: Better concurrency support
- **Batched Writes**: Reduced database overhead
- **Memory Efficient**: Streaming processing for large datasets
- **Index Optimization**: Strategic database indexes for fast lookups

### Recommended Settings

```bash
# For large datasets (>1000 questions)
--batch-size 20

# For development/testing
--batch-size 5 --test

# For production with rate limits
--batch-size 10
```

## Troubleshooting

### Common Issues

#### 1. Missing Checkpoint Directory
```bash
Error: No checkpoint directory found
```
**Solution**: Specify `--output-dir` or use `--checkpoint-dir` for export operations.

#### 2. CSV Export with "all" Table
```bash
Error: CSV format does not support 'all' table export
```
**Solution**: Use `--format json` for all tables, or specify specific table for CSV.

#### 3. OpenRouter API Errors
```bash
HTTP 402: Payment Required
```
**Solution**: Check OpenRouter account credits. These errors don't count toward retry limits.

#### 4. Database Locked
```bash
Database error: database is locked
```
**Solution**: Ensure no other instances are running. The system uses WAL mode for better concurrency.

### Debugging

Enable detailed logging by checking the log file:

```bash
# Log file location
{output_dir}/agent_evaluation.log

# View recent errors
tail -f {output_dir}/agent_evaluation.log | grep ERROR
```

### Recovery Procedures

#### Corrupted Checkpoint
```bash
# Clear specific checkpoint
python -c "
from checkpoint_manager import CheckpointManager
cm = CheckpointManager('/path/to/checkpoints')
cm.clear_checkpoint('dataset', 'model', 'scenario')
"
```

#### Force Export Before Corruption
```bash
# Emergency export
python agents.py --export-only \
  --checkpoint-dir /path/to/checkpoints \
  --format json \
  --table all \
  --output emergency_backup.json
```

## Data Migration

The system automatically migrates from legacy JSON checkpoint files to SQLite:

- **Automatic Detection**: Detects existing JSON files on first run
- **Seamless Migration**: Preserves all state and result data
- **Backup Preservation**: Original JSON files remain untouched

## Contributing

### Code Structure

```
src/evaluation/agents_eval/
├── agents.py              # Main evaluation logic and CLI
├── checkpoint_manager.py  # SQLite checkpoint management
├── prompts.py            # Evaluation criteria prompts
├── limits.py             # API rate limiting utilities
└── README.md            # This documentation
```

### Adding New Criteria

1. Create prompt class in `prompts.py`
2. Add evaluation agent in `agents.py`
3. Update result models with new fields
4. Extend database schema if needed

### Testing

```bash
# Quick system test
python agents.py --test \
  --results-dir test/data \
  --output-dir test/output

# Export test
python agents.py --export-only \
  --format json \
  --table all \
  --output test_export.json
```

---

*This documentation covers version 2.0 of the Evaluation Agents System with SQLite checkpointing and retry strategies.*