# WH Question Evaluation

Classifies Portuguese questions as WH-type or other based on the first word.

## What are WH Questions?

Questions starting with Portuguese question words:
- quem (who)
- o que / que (what)
- qual / quais (which)
- quando (when)
- onde (where)
- por que / porque (why)
- como (how)
- quanto / quantos / quanta / quantas (how much/many)

## Files

- `classifier.py` - Core classification logic
- `classify_wh_questions.py` - CLI script for batch processing
- `test_classifier.py` - Test suite

## Usage

### Python

```python
from evaluation.wh_evaluation import classify_question

classify_question("Quem é o autor?")  # Returns: 'WH'
classify_question("É verdade?")        # Returns: 'other'
```

### Command Line

```bash
# Use presets
python -m src.evaluation.wh_evaluation.classify_wh_questions --preset ptt5
python -m src.evaluation.wh_evaluation.classify_wh_questions --preset all

# Custom directory
python -m src.evaluation.wh_evaluation.classify_wh_questions \
  --input_dir data/outputs/my_models \
  --output_file results.csv
```

## Input Format

JSON files with `generated_question` field:

```json
[
  {"generated_question": "Quem é o protagonista?"},
  {"generated_question": "Onde se passa a história?"}
]
```

## Output

CSV with columns: Dataset, Prompt_Type, Model, Total_Questions, WH_Questions, WH_Percentage, Other_Questions, Other_Percentage

## Tests

```bash
pytest src/evaluation/wh_evaluation/test_classifier.py -v
```
