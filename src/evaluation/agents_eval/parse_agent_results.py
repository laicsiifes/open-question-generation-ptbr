#!/usr/bin/env python3
"""
Script to parse agent evaluation results and generate metrics grouped by dataset, model, and scenario.
Calculates average, mean, quantity, and standard deviation for each score metric.
Outputs results in a format easily exportable to LaTeX tables.
"""

import json
import pandas as pd
import numpy as np
import os
import glob
from typing import Dict, List, Any

def load_csv_results(csv_file_path: str) -> pd.DataFrame:
    """Load evaluation results from CSV file."""
    print(f"Loading evaluation results from {csv_file_path}...")
    df = pd.read_csv(csv_file_path)

    print(f"Loaded {len(df)} evaluation results")
    print(f"Columns: {list(df.columns)}")

    # Use the existing columns if they exist, otherwise rename
    if 'dataset_name' not in df.columns and 'dataset' in df.columns:
        df = df.rename(columns={'dataset': 'dataset_name'})
    if 'model_name' not in df.columns and 'model' in df.columns:
        df = df.rename(columns={'model': 'model_name'})

    return df

def extract_score_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    """Extract and organize score metrics from results DataFrame."""

    # Define the score fields we want to analyze
    score_fields = [
        'fluency_score',
        'grammar_score',
        'coherence_score',
        'answerability_score',
        'answer_correctness_score',
        'answer_relevance_score',
        'answer_completeness_score'
    ]

    # Filter out entries that don't have the required fields
    required_fields = ['dataset_name', 'model_name', 'scenario']
    df = df.dropna(subset=required_fields)

    print(f"Processing {len(df)} entries after filtering...")
    print(f"Unique datasets: {list(df['dataset_name'].drop_duplicates().values)}")
    print(f"Unique models: {list(df['model_name'].drop_duplicates().values)}")
    print(f"Unique scenarios: {list(df['scenario'].drop_duplicates().values)}")

    return df, score_fields

def calculate_metrics_by_group(df: pd.DataFrame, score_fields: List[str]) -> pd.DataFrame:
    """Calculate metrics grouped by dataset, model, and scenario."""

    results = []

    # Define question and answer criteria
    question_criteria = ['fluency_score', 'grammar_score', 'coherence_score', 'answerability_score']
    answer_criteria = ['answer_correctness_score', 'answer_relevance_score', 'answer_completeness_score']

    # Group by dataset, model, and scenario
    grouped = df.groupby(['dataset_name', 'model_name', 'scenario'])

    for (dataset, model, scenario), group in grouped:
        row = {
            'dataset': dataset,
            'model': model,
            'scenario': scenario,
            'count': len(group)
        }

        # Calculate metrics for each score field
        for score_field in score_fields:
            if score_field in group.columns:
                scores = group[score_field].dropna()
                if len(scores) > 0:
                    row[f'{score_field}_mean'] = scores.mean()
                    row[f'{score_field}_std'] = scores.std()
                    row[f'{score_field}_count'] = len(scores)
                else:
                    row[f'{score_field}_mean'] = None
                    row[f'{score_field}_std'] = None
                    row[f'{score_field}_count'] = 0
            else:
                row[f'{score_field}_mean'] = None
                row[f'{score_field}_std'] = None
                row[f'{score_field}_count'] = 0

        # Calculate overall mean for question criteria
        question_means = []
        for criterion in question_criteria:
            if f'{criterion}_mean' in row and row[f'{criterion}_mean'] is not None:
                question_means.append(row[f'{criterion}_mean'])

        if question_means:
            row['questions_overall_mean'] = np.mean(question_means)
            row['questions_overall_std'] = np.std(question_means)
            row['questions_overall_count'] = len(question_means)
        else:
            row['questions_overall_mean'] = None
            row['questions_overall_std'] = None
            row['questions_overall_count'] = 0

        # Calculate overall mean for answer criteria
        answer_means = []
        for criterion in answer_criteria:
            if f'{criterion}_mean' in row and row[f'{criterion}_mean'] is not None:
                answer_means.append(row[f'{criterion}_mean'])

        if answer_means:
            row['answers_overall_mean'] = np.mean(answer_means)
            row['answers_overall_std'] = np.std(answer_means)
            row['answers_overall_count'] = len(answer_means)
        else:
            row['answers_overall_mean'] = None
            row['answers_overall_std'] = None
            row['answers_overall_count'] = 0

        results.append(row)

    return pd.DataFrame(results)

def generate_latex_table(metrics_df: pd.DataFrame, score_field: str) -> str:
    """Generate a LaTeX table for a specific score metric."""

    # Filter for entries that have this score field
    filtered_df = metrics_df[metrics_df[f'{score_field}_count'] > 0].copy()

    if len(filtered_df) == 0:
        return f"% No data available for {score_field}\n"

    latex = []
    latex.append(f"% LaTeX table for {score_field}")
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append(f"\\caption{{{score_field.replace('_', ' ').title()} Metrics by Dataset, Model, and Scenario}}")
    latex.append(f"\\label{{tab:{score_field}}}")
    latex.append("\\begin{tabular}{|l|l|l|c|c|c|c|}")
    latex.append("\\hline")
    latex.append("Dataset & Model & Scenario & Count & Mean & Std Dev & Mean $\\pm$ Std \\\\")
    latex.append("\\hline")

    # Sort by dataset, then model, then scenario
    sorted_df = filtered_df.sort_values(['dataset', 'model', 'scenario'])

    for _, row in sorted_df.iterrows():
        dataset = row['dataset'].replace('_', '\\_')
        model = row['model'].replace('_', '\\_')
        scenario = row['scenario'].replace('_', '\\_')
        count = int(row[f'{score_field}_count'])
        mean_val = row[f'{score_field}_mean']
        std_val = row[f'{score_field}_std']

        if pd.isna(mean_val) or pd.isna(std_val):
            continue

        latex.append(f"{dataset} & {model} & {scenario} & {count} & {mean_val:.3f} & {std_val:.3f} & {mean_val:.3f} $\\pm$ {std_val:.3f} \\\\")

    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    latex.append("")

    return "\n".join(latex)

def find_best_results(metrics_df: pd.DataFrame, metric_columns: List[str]) -> Dict[str, Any]:
    """Find the best (highest) result for each metric column."""
    best_results = {}

    for col in metric_columns:
        if col in metrics_df.columns:
            # Find the maximum value for this column (ignoring NaN values)
            max_val = metrics_df[col].max()
            if not pd.isna(max_val):
                best_results[col] = max_val

    return best_results

def generate_summary_latex_table(metrics_df: pd.DataFrame) -> str:
    """Generate a comprehensive summary LaTeX table with all main metrics."""

    # Focus on the core metrics that are most commonly available
    core_metrics = ['fluency_score', 'grammar_score', 'coherence_score', 'answerability_score']

    # Find best results for each metric (for bolding)
    metric_columns = []
    for metric in core_metrics:
        metric_columns.extend([f'{metric}_mean'])
    metric_columns.extend(['questions_overall_mean'])
    best_results = find_best_results(metrics_df, metric_columns)

    latex = []
    latex.append("% Question metrics table")
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append("\\caption{Question Generation Evaluation Metrics}")
    latex.append("\\label{tab:question_metrics}")
    latex.append("\\scriptsize")  # Make font smaller
    latex.append("\\begin{tabular}{|p{2cm}|p{1.5cm}|p{2.5cm}|c|c|c|c|c|c|}")
    latex.append("\\hline")

    # Simplified header - only question metrics
    header = "Dataset & Model & Scenario & Count & Flu. & Gram. & Coh. & Ans. & Q.Ovr \\\\"
    latex.append(header)
    latex.append("\\hline")

    # Sort by dataset, then model, then scenario
    sorted_df = metrics_df.sort_values(['dataset', 'model', 'scenario'])

    for _, row in sorted_df.iterrows():
        # Check if this row has data for at least one core metric
        has_data = any(row[f'{metric}_count'] > 0 for metric in core_metrics)
        if not has_data:
            continue

        # Abbreviate names to fit
        dataset = row['dataset'].replace('fairytale_pt_br_qa', 'FT-BR').replace('_', '\\_')
        model = row['model'].replace('flan_t5_', 'T5-').replace('_', '\\_')

        # Map scenarios to new nomenclature
        scenario_mapping = {
            'in_ctx_out_question_answer': 'context_and_answer',
            'in_ctx_ans_out_question': 'context_only',
            'in_ctx_out_question': 'context_only',
            'question_answer': 'generate_qa_pair',
            'question': 'generate_qa_pair',
            'ans_question': 'context_only'
        }
        original_scenario = row['scenario']
        scenario = scenario_mapping.get(original_scenario, original_scenario)
        scenario = scenario.replace('_', '\\_')
        count = int(row['count'])

        line = f"{dataset} & {model} & {scenario} & {count}"

        # Add individual metrics (means only)
        for metric in core_metrics:
            mean_val = row[f'{metric}_mean']

            if pd.isna(mean_val) or row[f'{metric}_count'] == 0:
                line += " & --"
            else:
                # Bold if this is the best result
                col_name = f'{metric}_mean'
                if col_name in best_results and abs(mean_val - best_results[col_name]) < 0.001:
                    line += f" & \\textbf{{{mean_val:.2f}}}"
                else:
                    line += f" & {mean_val:.2f}"

        # Add questions overall mean
        q_mean = row['questions_overall_mean']
        if pd.isna(q_mean) or row['questions_overall_count'] == 0:
            line += " & --"
        else:
            if 'questions_overall_mean' in best_results and abs(q_mean - best_results['questions_overall_mean']) < 0.001:
                line += f" & \\textbf{{{q_mean:.2f}}}"
            else:
                line += f" & {q_mean:.2f}"

        line += " \\\\"
        latex.append(line)

    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("\\normalsize")  # Reset font size
    latex.append("\\end{table}")
    latex.append("")
    latex.append("% Legend: Flu.=Fluency, Gram.=Grammar, Coh.=Coherence, Ans.=Answerability")
    latex.append("% Q.Ovr=Questions Overall")
    latex.append("% Best results in each column are shown in bold")
    latex.append("")

    return "\n".join(latex)

def generate_answer_metrics_table(metrics_df: pd.DataFrame) -> str:
    """Generate a LaTeX table specifically for answer metrics."""

    # Focus on answer-related metrics
    answer_metrics = ['answer_correctness_score', 'answer_relevance_score', 'answer_completeness_score']

    # Find best results for answer metrics (for bolding)
    metric_columns = []
    for metric in answer_metrics:
        metric_columns.extend([f'{metric}_mean'])
    metric_columns.extend(['answers_overall_mean'])
    best_results = find_best_results(metrics_df, metric_columns)

    # Filter for rows that have answer data
    answer_data_df = metrics_df[metrics_df['answers_overall_count'] > 0].copy()

    if len(answer_data_df) == 0:
        return "% No answer metrics data available\n"

    latex = []
    latex.append("% Answer metrics table")
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append("\\caption{Answer Generation Evaluation Metrics}")
    latex.append("\\label{tab:answer_metrics}")
    latex.append("\\scriptsize")
    latex.append("\\begin{tabular}{|p{2cm}|p{1.5cm}|p{2.5cm}|c|c|c|c|c|}")
    latex.append("\\hline")

    # Header for answer metrics
    header = "Dataset & Model & Scenario & Count & Correct. & Relev. & Compl. & A.Ovr \\\\"
    latex.append(header)
    latex.append("\\hline")

    # Sort by dataset, then model, then scenario
    sorted_df = answer_data_df.sort_values(['dataset', 'model', 'scenario'])

    for _, row in sorted_df.iterrows():
        # Abbreviate names to fit
        dataset = row['dataset'].replace('fairytale_pt_br_qa', 'FT-BR').replace('_', '\\_')
        model = row['model'].replace('flan_t5_', 'T5-').replace('_', '\\_')

        # Map scenarios to new nomenclature
        scenario_mapping = {
            'in_ctx_out_question_answer': 'context_and_answer',
            'in_ctx_ans_out_question': 'context_only',
            'in_ctx_out_question': 'context_only',
            'question_answer': 'generate_qa_pair',
            'question': 'generate_qa_pair',
            'ans_question': 'context_only'
        }
        original_scenario = row['scenario']
        scenario = scenario_mapping.get(original_scenario, original_scenario)
        scenario = scenario.replace('_', '\\_')
        count = int(row['count'])

        line = f"{dataset} & {model} & {scenario} & {count}"

        # Add individual answer metrics
        for metric in answer_metrics:
            mean_val = row[f'{metric}_mean']

            if pd.isna(mean_val) or row[f'{metric}_count'] == 0:
                line += " & --"
            else:
                # Bold if this is the best result
                col_name = f'{metric}_mean'
                if col_name in best_results and abs(mean_val - best_results[col_name]) < 0.001:
                    line += f" & \\textbf{{{mean_val:.2f}}}"
                else:
                    line += f" & {mean_val:.2f}"

        # Add answers overall mean
        a_mean = row['answers_overall_mean']
        if pd.isna(a_mean) or row['answers_overall_count'] == 0:
            line += " & --"
        else:
            if 'answers_overall_mean' in best_results and abs(a_mean - best_results['answers_overall_mean']) < 0.001:
                line += f" & \\textbf{{{a_mean:.2f}}}"
            else:
                line += f" & {a_mean:.2f}"

        line += " \\\\"
        latex.append(line)

    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("\\normalsize")
    latex.append("\\end{table}")
    latex.append("")
    latex.append("% Legend: Correct.=Correctness, Relev.=Relevance, Compl.=Completeness")
    latex.append("% A.Ovr=Answers Overall")
    latex.append("% Best results in each column are shown in bold")
    latex.append("")

    return "\n".join(latex)

def main():
    # Load evaluation results from CSV
    csv_file = "/Users/tiagobraga/Projects/qg-project/data/outputs/pretrained/agent_evaluations/all_question_evaluations_pira.csv"
    df = load_csv_results(csv_file)

    # Check if we have any data
    if df.empty:
        print("No data found in CSV file!")
        return

    # Extract metrics
    df, score_fields = extract_score_metrics(df)

    # Calculate grouped metrics
    print("Calculating metrics by group...")
    metrics_df = calculate_metrics_by_group(df, score_fields)

    # Save detailed metrics to CSV
    csv_output = "/Users/tiagobraga/Projects/qg-project/data/outputs/pretrained/detailed_metrics.csv"
    metrics_df.to_csv(csv_output, index=False)
    print(f"Detailed metrics saved to: {csv_output}")

    # Generate LaTeX tables
    latex_output = "/Users/tiagobraga/Projects/qg-project/data/outputs/pretrained/latex_tables.tex"

    with open(latex_output, 'w', encoding='utf-8') as f:
        # Question metrics table
        f.write(generate_summary_latex_table(metrics_df))
        f.write("\n\n")

        # Answer metrics table
        f.write(generate_answer_metrics_table(metrics_df))
        f.write("\n\n")

        # Individual metric tables
        for score_field in score_fields:
            if any(metrics_df[f'{score_field}_count'] > 0):
                f.write(generate_latex_table(metrics_df, score_field))
                f.write("\n\n")

    print(f"LaTeX tables saved to: {latex_output}")

    # Print summary statistics
    print("\n=== SUMMARY STATISTICS ===")
    print(f"Total unique combinations: {len(metrics_df)}")
    print(f"Total evaluations processed: {metrics_df['count'].sum()}")

    print("\nDataset distribution:")
    dataset_counts = metrics_df.groupby('dataset')['count'].sum()
    for dataset, count in dataset_counts.items():
        print(f"  {dataset}: {count}")

    print("\nModel distribution:")
    model_counts = metrics_df.groupby('model')['count'].sum()
    for model, count in model_counts.items():
        print(f"  {model}: {count}")

    print("\nScenario distribution:")
    scenario_counts = metrics_df.groupby('scenario')['count'].sum()
    for scenario, count in scenario_counts.items():
        print(f"  {scenario}: {count}")

if __name__ == "__main__":
    main()