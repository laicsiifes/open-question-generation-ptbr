#!/usr/bin/env python3
"""
Script to evaluate all prediction results in data/outputs/pretrained/ directory
using the same metrics as in src/evaluation_measures.py
"""

import os
import json
import pandas as pd
from pathlib import Path
import sys
sys.path.append('')
from evaluation_measures import compute_eval_metrics

def load_predictions(file_path, scenario):
    """Load predictions from JSON file and extract questions and answers based on scenario"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    reference_questions = []
    generated_questions = []
    reference_answers = []
    generated_answers = []
    
    for item in data:
        # Always extract questions (but validate they are not None/empty)
        if ('reference_question' in item and 'generated_question' in item and
            item['reference_question'] and item['generated_question'] and
            str(item['reference_question']).strip() and str(item['generated_question']).strip()):
            reference_questions.append(str(item['reference_question']).strip())
            generated_questions.append(str(item['generated_question']).strip())
        
        # Only extract answers for generate_qa_pair scenario
        if (scenario == 'generate_qa_pair' and 
            'reference_answer' in item and 'generated_answer' in item and
            item['reference_answer'] and item['generated_answer'] and
            str(item['reference_answer']).strip() and str(item['generated_answer']).strip()):
            reference_answers.append(str(item['reference_answer']).strip())
            generated_answers.append(str(item['generated_answer']).strip())
    
    return reference_questions, generated_questions, reference_answers, generated_answers

def extract_model_name(filename):
    """Extract model name from prediction filename"""
    # Remove .json extension and _predictions suffix
    name = filename.replace('.json', '').replace('_predictions', '')
    return name

def process_all_predictions():
    """Process all prediction files and compute metrics"""
    results = []
    base_path = Path('../data/outputs/pretrained')
    
    for dataset_dir in base_path.iterdir():
        if not dataset_dir.is_dir():
            continue
            
        dataset_name = dataset_dir.name
        print(f"Processing dataset: {dataset_name}")
        
        for config_dir in dataset_dir.iterdir():
            if not config_dir.is_dir():
                continue
                
            scenario = config_dir.name  # This is the scenario/configuration
            print(f"  Processing scenario: {scenario}")
            
            # Look for all prediction files in this configuration directory
            prediction_files = list(config_dir.glob('*_predictions.json'))
            
            if not prediction_files:
                print(f"    Warning: No prediction files found in {config_dir}")
                continue
            
            for pred_file in prediction_files:
                model_name = extract_model_name(pred_file.name)
                print(f"    Processing model: {model_name}")
                
                try:
                    ref_questions, gen_questions, ref_answers, gen_answers = load_predictions(pred_file, scenario)
                    
                    if len(ref_questions) == 0 or len(gen_questions) == 0:
                        print(f"      Warning: No valid question pairs found in {pred_file}")
                        continue
                    
                    # Compute question metrics
                    question_metrics = compute_eval_metrics(ref_questions, gen_questions)
                    
                    result = {
                        'Dataset': dataset_name,
                        'Scenario': scenario,
                        'Model': model_name,
                        'Question_Sample_Count': len(ref_questions),
                        'Q_BLEU': question_metrics['bleu'],
                        'Q_METEOR': question_metrics['meteor'],
                        'Q_Rouge-1 F1': question_metrics['rouge1'],
                        'Q_Rouge-2 F1': question_metrics['rouge2'],
                        'Q_RougeL F1': question_metrics['rougeL'],
                        'Q_BertScore F1': question_metrics['bert_score_f1']
                    }
                    
                    # Compute answer metrics only for generate_qa_pair scenario
                    if scenario == 'generate_qa_pair' and len(ref_answers) > 0 and len(gen_answers) > 0:
                        answer_metrics = compute_eval_metrics(ref_answers, gen_answers)
                        result.update({
                            'Answer_Sample_Count': len(ref_answers),
                            'A_BLEU': answer_metrics['bleu'],
                            'A_METEOR': answer_metrics['meteor'],
                            'A_Rouge-1 F1': answer_metrics['rouge1'],
                            'A_Rouge-2 F1': answer_metrics['rouge2'],
                            'A_RougeL F1': answer_metrics['rougeL'],
                            'A_BertScore F1': answer_metrics['bert_score_f1']
                        })
                    else:
                        result.update({
                            'Answer_Sample_Count': 0,
                            'A_BLEU': None,
                            'A_METEOR': None,
                            'A_Rouge-1 F1': None,
                            'A_Rouge-2 F1': None,
                            'A_RougeL F1': None,
                            'A_BertScore F1': None
                        })
                    
                    results.append(result)
                    
                    # Save individual model results to CSV in the same directory
                    model_csv_path = pred_file.parent / f"{model_name}_evaluation_results.csv"
                    model_df = pd.DataFrame([result])
                    model_df.to_csv(model_csv_path, index=False, float_format='%.4f')
                    print(f"      Model results saved to: {model_csv_path}")
                    
                    print(f"      Question metrics computed successfully ({len(ref_questions)} samples)")
                    if scenario == 'generate_qa_pair' and len(ref_answers) > 0:
                        print(f"      Answer metrics computed successfully ({len(ref_answers)} samples)")
                    
                except Exception as e:
                    print(f"      Error processing {pred_file}: {e}")
                    continue
    
    return results

def main():
    """Main function to run evaluation and save results"""
    print("Starting evaluation of pretrained model results...")
    print("=" * 60)
    
    results = process_all_predictions()
    
    if not results:
        print("No results found to evaluate!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Sort by dataset, scenario, and model for better readability
    df = df.sort_values(['Dataset', 'Scenario', 'Model']).reset_index(drop=True)
    
    # Display results
    print("\nEvaluation Results:")
    print("=" * 60)
    print(df.to_string(index=False, float_format='%.4f'))
    
    # Save to CSV
    output_file = 'data/outputs/pretrained_evaluation_results.csv'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False, float_format='%.4f')
    print(f"\nResults saved to: {output_file}")
    
    # Print summary statistics by scenario
    print("\nDetailed Results by Scenario:")
    print("=" * 60)
    
    for scenario in df['Scenario'].unique():
        scenario_data = df[df['Scenario'] == scenario]
        print(f"\n{scenario.upper()} SCENARIO:")
        print("-" * 60)
        
        # Display all results for this scenario
        display_cols = ['Dataset', 'Model', 'Question_Sample_Count', 
                       'Q_BLEU', 'Q_METEOR', 'Q_Rouge-1 F1', 'Q_Rouge-2 F1', 'Q_RougeL F1', 'Q_BertScore F1']
        
        if scenario == 'generate_qa_pair':
            display_cols.extend(['Answer_Sample_Count', 'A_BLEU', 'A_METEOR', 
                               'A_Rouge-1 F1', 'A_Rouge-2 F1', 'A_RougeL F1', 'A_BertScore F1'])
        
        print(scenario_data[display_cols].to_string(index=False, float_format='%.4f'))
        
        # Print summary statistics
        print(f"\nSummary Statistics for {scenario}:")
        question_cols = ['Q_BLEU', 'Q_METEOR', 'Q_Rouge-1 F1', 'Q_Rouge-2 F1', 'Q_RougeL F1', 'Q_BertScore F1']
        print("\nQuestion Metrics:")
        print(scenario_data[question_cols].describe().to_string(float_format='%.4f'))
        
        # Only show answer metrics for generate_qa_pair scenario
        if scenario == 'generate_qa_pair':
            answer_cols = ['A_BLEU', 'A_METEOR', 'A_Rouge-1 F1', 'A_Rouge-2 F1', 'A_RougeL F1', 'A_BertScore F1']
            answer_data = scenario_data[answer_cols].dropna()
            if not answer_data.empty:
                print("\nAnswer Metrics:")
                print(answer_data.describe().to_string(float_format='%.4f'))
    
    # Print summary statistics by model
    print("\nSummary Statistics by Model:")
    print("=" * 60)
    
    question_cols = ['Q_BLEU', 'Q_METEOR', 'Q_Rouge-1 F1', 'Q_Rouge-2 F1', 'Q_RougeL F1', 'Q_BertScore F1']
    answer_cols = ['A_BLEU', 'A_METEOR', 'A_Rouge-1 F1', 'A_Rouge-2 F1', 'A_RougeL F1', 'A_BertScore F1']
    
    for model in df['Model'].unique():
        model_data = df[df['Model'] == model]
        print(f"\n{model}:")
        print("Question Metrics:")
        print(model_data[question_cols].describe().to_string(float_format='%.4f'))
        
        # Show answer metrics if available
        answer_data = model_data[answer_cols].dropna()
        if not answer_data.empty:
            print("Answer Metrics:")
            print(answer_data.describe().to_string(float_format='%.4f'))

if __name__ == "__main__":
    main()