#!/usr/bin/env python3
"""
Collect and summarize accuracy results for a given dataset across all available
model/B (budget) combinations from JSONL result files.
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from multiprocessing import Pool, cpu_count

from env_vars import RESULTS_DIR


def parse_filename(filename: str) -> dict | None:
    """
    Parse a result filename to extract model, dataset, method, B value, and hyperparameters.
    Expected format: inference_{model}_{dataset}_{method}_B{budget}[_hyperparam1value1_hyperparam2value2...]_chunk{N}.jsonl
    Example: inference_qwen_aime_deer_B16324_threshold0.95_stop-wordWait_chunk0.jsonl
    """
    # Pattern to capture model, dataset, method, B, optional hyperparams (including negative values and string values), and chunk
    pattern = r"inference_(.+?)_(.+?)_(.+?)_B(\d+)((?:_[a-zA-Z]+(?:-[a-zA-Z]+)*(?:-?[0-9.]+(?:e[+-]?\d+)?|[a-zA-Z]+))*)_chunk(\d+)\.jsonl"
    match = re.match(pattern, filename)
    if match:
        hyperparams_str = match.group(5)  # e.g., "_threshold0.95_stop-wordWait" or ""
        hyperparams = {}
        if hyperparams_str:
            # Parse each hyperparam like "_threshold0.95", "_entropy_decoding_steps20", "_stop-wordWait"
            # Use specific known string values to avoid ambiguous parsing
            hyperparam_pattern = r"_([a-zA-Z]+(?:-[a-zA-Z]+)*)(-?[0-9.]+(?:e[+-]?\d+)?|Wait|Alternatively|newline|True|False)"
            for hp_match in re.finditer(hyperparam_pattern, hyperparams_str):
                param_name = hp_match.group(1)
                param_value = hp_match.group(2)
                # Try to convert to float/int, or keep as string
                try:
                    if '.' in param_value:
                        hyperparams[param_name] = float(param_value)
                    elif param_value.isdigit() or (param_value.startswith('-') and param_value[1:].isdigit()):
                        hyperparams[param_name] = int(param_value)
                    else:
                        hyperparams[param_name] = param_value  # Keep as string (e.g., "Wait")
                except ValueError:
                    hyperparams[param_name] = param_value
        return {
            "model": match.group(1),
            "dataset": match.group(2),
            "method": match.group(3),
            "B": int(match.group(4)),
            "hyperparams": hyperparams,
            "chunk": int(match.group(6)),
        }
    return None


def compute_minimal_prefixes(names: list[str]) -> dict[str, str]:
    """
    Compute minimal unique prefix for each name in the list.
    Returns a dict mapping original name -> minimal prefix.
    """
    prefixes = {}
    for idx, name in enumerate(names):
        min_prefix = name
        for length in range(1, len(name) + 1):
            prefix = name[:length]
            # Check if this prefix is unique among all names
            unique = True
            for other in names:
                if other == name:
                    continue
                if other.startswith(prefix):
                    unique = False
                    break
            if unique:
                min_prefix = prefix
                break
        prefixes[name] = min_prefix
    return prefixes


def format_method_with_hyperparams(method: str, hyperparams: dict, prefix_map: dict[str, str] | None = None) -> str:
    """
    Format method name with hyperparameters for display.
    Example: "deer" + {"threshold": 0.95} -> "deer (thr=0.95)" with prefix_map
    """
    if not hyperparams:
        return method
    if prefix_map is None:
        prefix_map = {k: k for k in hyperparams}
    params_str = ", ".join(f"{prefix_map.get(k, k)}={v}" for k, v in sorted(hyperparams.items()))
    return f"{method} ({params_str})"



def process_single_file(task_info: tuple[str, dict, dict[str, str], int, int | None]) -> tuple[str, str, int, list[tuple[bool, int, int]]]:
    """Worker function to process a single JSONL file or a chunk of it."""
    filename, parsed, prefix_map, start_offset, end_offset = task_info
    filepath = Path(filename)
    
    file_results = []
    with open(filepath, "rb") as f:
        if start_offset > 0:
            f.seek(start_offset)
            # Find the start of the next line
            if f.read(1) != b'\n':
                f.readline()
        
        while True:
            current_pos = f.tell()
            if end_offset is not None and current_pos >= end_offset:
                break
                
            line = f.readline()
            if not line:
                break
                
            line = line.strip()
            if line:
                try:
                    entry = json.loads(line)
                    is_correct = entry.get("validation", {}).get("is_correct", False)
                    method_output = entry.get("method_output", {})
                    response_tokens = method_output.get("response_tokens", 0)
                    work = method_output.get("work", 0)
                    file_results.append((is_correct, response_tokens, work))
                except (json.JSONDecodeError, ValueError):
                    continue
    
    model = parsed["model"]
    method = parsed["method"]
    hyperparams = parsed.get("hyperparams", {})
    method_display = format_method_with_hyperparams(method, hyperparams, prefix_map)
    B = parsed["B"]
    
    return model, method_display, B, file_results


def get_file_chunks(filepath: Path, chunk_size: int) -> list[tuple[int, int | None]]:
    """Split a file into byte-range chunks."""
    file_size = filepath.stat().st_size
    chunks = []
    for start in range(0, file_size, chunk_size):
        end = start + chunk_size
        if end >= file_size:
            chunks.append((start, None))
        else:
            chunks.append((start, end))
    return chunks


def collect_results(results_dir: str, dataset: str) -> dict:
    """
    Collect all results for a given dataset.
    Returns a nested dict: {model: {method_display: {B: [(is_correct, response_tokens, work), ...]}}}
    where method_display includes hyperparameters like "deer (thr=0.95)"
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    # First pass: collect all hyperparameter names and identify files
    all_hyperparam_names = set()
    parsed_files = []
    for filename in os.listdir(results_path):
        if not filename.endswith(".jsonl"):
            continue
        
        parsed = parse_filename(filename)
        if parsed is None:
            continue
        
        if parsed["dataset"] != dataset:
            continue
        
        parsed_files.append((filename, parsed))
        all_hyperparam_names.update(parsed.get("hyperparams", {}).keys())
    
    # Compute minimal prefixes for all hyperparameter names
    prefix_map = compute_minimal_prefixes(list(all_hyperparam_names))
    
    # Second pass: prepare tasks for parallel execution
    tasks = []
    # Threshold for intra-file parallelization (200MB)
    INTRA_FILE_THRESHOLD = 200 * 1024 * 1024 
    # Chunk size for large files (100MB)
    CHUNK_SIZE = 100 * 1024 * 1024
    
    for filename, parsed in parsed_files:
        filepath = results_path / filename
        file_size = filepath.stat().st_size
        
        if file_size > INTRA_FILE_THRESHOLD:
            chunks = get_file_chunks(filepath, CHUNK_SIZE)
            for start_offset, end_offset in chunks:
                tasks.append((str(filepath), parsed, prefix_map, start_offset, end_offset))
        else:
            tasks.append((str(filepath), parsed, prefix_map, 0, None))
    
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    # Use multiprocessing pool to process all tasks
    num_workers = min(cpu_count(), len(tasks)) if tasks else 1
    if num_workers > 1:
        with Pool(processes=num_workers) as pool:
            for model, method_display, B, file_results in pool.imap_unordered(process_single_file, tasks):
                results[model][method_display][B].extend(file_results)
    else:
        for task in tasks:
            model, method_display, B, file_results = process_single_file(task)
            results[model][method_display][B].extend(file_results)
    
    return results


def compute_metrics(data_list: list[tuple[bool, int, int]]) -> tuple[float, int, float, float, float, float, float, float]:
    """Compute accuracy, count, and various token/work averages from a list of (is_correct, response_tokens, work) tuples."""
    if not data_list:
        return 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n_correct = sum(1 for is_correct, _, _ in data_list if is_correct)
    total = len(data_list)
    avg_response_tokens = sum(response_tokens for _, response_tokens, _ in data_list) / total
    avg_work = sum(work for _, _, work in data_list) / total
    
    sum_cor_tok = sum(r for c, r, _ in data_list if c)
    sum_inc_tok = sum(r for c, r, _ in data_list if not c)
    sum_cor_work = sum(w for c, _, w in data_list if c)
    sum_inc_work = sum(w for c, _, w in data_list if not c)
    
    n_incorrect = total - n_correct
    avg_cor_tok = sum_cor_tok / n_correct if n_correct > 0 else 0.0
    avg_inc_tok = sum_inc_tok / n_incorrect if n_incorrect > 0 else 0.0
    avg_cor_work = sum_cor_work / n_correct if n_correct > 0 else 0.0
    avg_inc_work = sum_inc_work / n_incorrect if n_incorrect > 0 else 0.0

    return n_correct / total * 100, total, avg_response_tokens, avg_work, avg_cor_tok, avg_inc_tok, avg_cor_work, avg_inc_work


def print_results_table(results: dict, dataset: str, extended: bool = False):
    """Print a formatted table of results."""
    if not results:
        print(f"No results found for dataset: {dataset}")
        return
    
    if extended:
        header = f"{'Model':<20} {'Method':<62} {'B':>6} {'Accuracy':>8} {'Avg Resp Tok':>12} {'Avg Work':>8} {'Avg Cor Tok':>11} {'Avg Inc Tok':>11} {'Avg Cor Work':>12} {'Avg Inc Work':>12} {'N':>4}"
        width = len(header)
    else:
        header = f"{'Model':<20} {'Method':<62} {'B':>6} {'Accuracy':>8} {'Avg Resp Tok':>10} {'Avg Work':>8} {'N':>4}"
        width = 114

    print(f"\n{'='*width}")
    print(f"Results for dataset: {dataset}")
    print(f"{'='*width}\n")
    
    # Header
    print(header)
    print("-" * len(header))
    
    # Collect all rows and sort
    rows = []
    for model in results.keys():
        for method in results[model].keys():
            for B in results[model][method].keys():
                rows.append((model, method, B))
    
    # Sort by model, method, B
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    
    for model, method, B in rows:
        acc, n, avg_response_tokens, avg_work, avg_cor_tok, avg_inc_tok, avg_cor_work, avg_inc_work = compute_metrics(results[model][method][B])
        if extended:
            row = f"{model:<20} {method:<62} {B:>6} {acc:>7.1f}% {avg_response_tokens:>12.0f} {avg_work:>8.0f} {avg_cor_tok:>11.0f} {avg_inc_tok:>11.0f} {avg_cor_work:>12.0f} {avg_inc_work:>12.0f} {n:>4}"
        else:
            row = f"{model:<20} {method:<62} {B:>6} {acc:>7.1f}% {avg_response_tokens:>10.0f} {avg_work:>8.0f} {n:>4}"
        print(row)
    
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Summarize accuracy results for a dataset across model/B combinations"
    )
    parser.add_argument(
        "dataset",
        type=str,
        help="Dataset name to filter results (e.g., 'aime', 'math', etc.)"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=RESULTS_DIR,
        help="Path to results directory (default: RESULTS_DIR from env_vars.py)"
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include additional columns for correct and incorrect rollouts"
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    print(f"Looking for results in: {results_dir}")
    
    results = collect_results(str(results_dir), args.dataset)
    print_results_table(results, args.dataset, args.extended)


if __name__ == "__main__":
    main()
