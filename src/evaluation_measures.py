import os
import json
import argparse
import numpy as np
import pandas as pd
from nltk.translate.bleu_score import corpus_bleu
from evaluate import load

def compute_bleu(references, hypothesis):
    """Compute BLEU score for the generated questions"""
    references = [[reference.split()] for reference in references]
    hypothesis = [hypothesis.split() for hypothesis in hypothesis]
    bleu_scores = corpus_bleu(references, hypothesis)
    return np.mean(bleu_scores)

def compute_meteor(reference, hypothesis):
    """Compute METEOR score for the generated questions"""
    metric = load('meteor')
    results = metric.compute(predictions=hypothesis, references=reference)
    return results['meteor']

def compute_rouge(reference, hypothesis):
    """Compute ROUGE scores for the generated questions"""
    metric = load('rouge')
    results = metric.compute(predictions=hypothesis, references=reference, use_stemmer=False)
    return results

def compute_bertscore(reference, hypothesis):
    """Compute BERTScore for the generated questions"""
    try:
        from bert_score import BERTScorer
        scorer = BERTScorer(lang='pt', rescale_with_baseline=False)
        precision, recall, f1_score = scorer.score(hypothesis, reference, verbose=False)
        return {
            'precision': precision.mean().item(),
            'recall': recall.mean().item(),
            'f1_score': f1_score.mean().item()
        }
    except ImportError:
        print("WARNING: bert_score not installed. Install with: pip install bert_score")
        print("Returning BERTScore of 0.0 for all metrics")
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
    except Exception as e:
        print(f"ERROR computing BERTScore: {str(e)}")
        print("Returning BERTScore of 0.0 for all metrics")
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }

def compute_eval_metrics(references, predictions):
    """Compute all evaluation metrics"""
    metrics = {}
    
    # BLEU
    bleu_score = compute_bleu(references, predictions)
    metrics["bleu"] = bleu_score
    
    # METEOR
    meteor_score = compute_meteor(references, predictions)
    metrics["meteor"] = meteor_score
    
    # ROUGE
    rouge_scores = compute_rouge(references, predictions)
    metrics["rouge1"] = rouge_scores["rouge1"]
    metrics["rouge2"] = rouge_scores["rouge2"]
    metrics["rougeL"] = rouge_scores["rougeL"]
    
    # BERTScore
    bert_scores = compute_bertscore(references, predictions)
    metrics["bert_score_f1"] = bert_scores["f1_score"]
    
    return metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Calculate evaluation metrics for generated questions")
    parser.add_argument(
        "--results_file",
        type=str,
        required=True,
        help="JSON file containing generated questions"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output file for evaluation metrics (CSV)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="model",
        help="Name of the model to include in results"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load results
    with open(args.results_file, "r", encoding="utf-8") as f:
        results = json.load(f)
    
    # Extract questions
    reference_questions = [r["reference_question"] for r in results]
    generated_questions = [r["generated_question"] for r in results]
    
    # Compute metrics
    metrics = compute_eval_metrics(reference_questions, generated_questions)
    
    # Print metrics
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")
    
    # Create DataFrame for CSV output
    df = pd.DataFrame({
        "Model": [args.model_name],
        "Rouge-1 F1": [metrics["rouge1"]],
        "Rouge-2 F1": [metrics["rouge2"]],
        "RougeL F1": [metrics["rougeL"]],
        "BertScore F1": [metrics["bert_score_f1"]],
        "BLEU": [metrics["bleu"]],
        "METEOR": [metrics["meteor"]]
    })
    
    # Save to CSV if output file specified
    if args.output_file:
        output_dir = os.path.dirname(args.output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        df.to_csv(args.output_file, index=False)
        print(f"Metrics saved to {args.output_file}")

if __name__ == "__main__":
    main()