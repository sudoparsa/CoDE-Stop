import argparse
import glob
import os
import re
from collections import defaultdict

from models import MODEL_REGISTRY
from env_vars import RESULTS_DIR
from inference import METHOD_REGISTRY, METHOD_HYPERPARAMS, build_hyperparams_suffix
from dataset_loader import DATASET_REGISTRY


def extract_chunk_idx(filepath: str):
    match = re.search(r'_chunk(\d+)\.jsonl$', filepath)
    return int(match.group(1)) if match else -1


def compact_experiment(output_dir: str, model: str, dataset: str, method: str, B: int, hyperparams_suffix: str = "", dry_run: bool = False) -> bool:
    """
    Compact all chunk files for a single experiment into chunk0.
    Returns True if compaction was performed, False otherwise.
    """
    # Find all chunk files for this experiment
    pattern = os.path.join(output_dir, f"inference_{model}_{dataset}_{method}_B{B}{hyperparams_suffix}_chunk*.jsonl")
    chunk_files = glob.glob(pattern)
    if not chunk_files:
        print(f"No chunk files found matching pattern: {pattern}")
        return False

    # Sort files by chunk index
    chunk_files_with_idx = [(f, extract_chunk_idx(f)) for f in chunk_files]
    chunk_files_with_idx.sort(key=lambda x: x[1])

    # Skip if only one chunk file exists
    if len(chunk_files) == 1:
        # print(f"Only one chunk file exists for {model}/{dataset}/{method}/B{B}{hyperparams_suffix}, skipping.")
        return False

    print(f"\nCompacting {model}/{dataset}/{method}/B{B}{hyperparams_suffix}:")
    print(f"  Found {len(chunk_files)} chunk files")
    # for filepath, idx in chunk_files_with_idx:
    #     print(f"    chunk {idx}: {os.path.basename(filepath)}")

    # Collect all lines from all chunk files
    all_lines = []
    for filepath, idx in chunk_files_with_idx:
        with open(filepath, 'r') as f:
            lines = f.readlines()
            # print(f"    Read {len(lines)} lines from chunk {idx}")
            all_lines.extend(lines)

    print(f"  Total lines collected: {len(all_lines)}")

    chunk0_file = os.path.join(output_dir, f"inference_{model}_{dataset}_{method}_B{B}{hyperparams_suffix}_chunk0.jsonl")
    if dry_run:
        print(f"  [DRY RUN] Would write {len(all_lines)} lines to {os.path.basename(chunk0_file)}")
        for filepath, idx in chunk_files_with_idx:
            if idx != 0:
                print(f"  [DRY RUN] Would delete {os.path.basename(filepath)}")
        return True

    # Write all lines to chunk0 file
    with open(chunk0_file, 'w') as f:
        f.writelines(all_lines)
    print(f"  Wrote {len(all_lines)} lines to {os.path.basename(chunk0_file)}")

    # Delete other chunk files
    deleted_count = 0
    for filepath, idx in chunk_files_with_idx:
        if idx != 0:
            os.remove(filepath)
            deleted_count += 1

    print(f"  Compaction complete: {deleted_count} chunk files deleted")
    return True


def discover_experiments(output_dir: str) -> list[tuple[str, str, str, int, str]]:
    """
    Discover all unique experiment combinations from existing chunk files.
    Returns a list of (model, dataset, method, B, hyperparams_suffix) tuples.
    """
    pattern = os.path.join(output_dir, "inference_*_chunk*.jsonl")
    all_files = glob.glob(pattern)
    
    # Build regex dynamically from registries
    methods_pattern = '|'.join(re.escape(m) for m in METHOD_REGISTRY.keys())
    datasets_pattern = '|'.join(re.escape(d) for d in DATASET_REGISTRY.keys())
    # Updated regex to capture optional hyperparameters suffix (handles both numeric and string values)
    experiment_regex = re.compile(
        rf'inference_(.+?)_({datasets_pattern})_({methods_pattern})_B(\d+)((?:_[a-zA-Z-]+(?:[0-9.]+|[a-zA-Z]+))*)_chunk\d+\.jsonl$'
    )
    
    experiments = set()
    for filepath in all_files:
        filename = os.path.basename(filepath)
        match = experiment_regex.match(filename)
        if match:
            model, dataset, method, B, hyperparams_suffix = match.groups()
            experiments.add((model, dataset, method, int(B), hyperparams_suffix))
    
    return sorted(experiments)


def compact_all(output_dir: str, dry_run: bool = False) -> None:
    """Discover and compact all experiments in the output directory."""
    experiments = discover_experiments(output_dir)
    
    if not experiments:
        print(f"No experiments found in {output_dir}")
        return
    
    print(f"Discovered {len(experiments)} experiment(s):")
    for model, dataset, method, B, hyperparams_suffix in experiments:
        print(f"  - {model}/{dataset}/{method}/B{B}{hyperparams_suffix}")
    
    compacted = 0
    for model, dataset, method, B, hyperparams_suffix in experiments:
        if compact_experiment(output_dir, model, dataset, method, B, hyperparams_suffix, dry_run):
            compacted += 1
    
    print(f"\n{'Would compact' if dry_run else 'Compacted'} {compacted} experiment(s)")


def main():
    parser = argparse.ArgumentParser(
        description="Compact inference results from multiple chunk files into a single file"
    )
    parser.add_argument('--model', type=str, default=None,
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Name of the model')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_REGISTRY.keys()),
                        help='Name of the dataset')
    parser.add_argument('--method', type=str, default=None,
                        choices=list(METHOD_REGISTRY.keys()),
                        help='Inference method')
    parser.add_argument('--max-new-tokens', '-B', type=int, default=None,
                        help='Maximum number of new tokens (B value)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory containing results (default: RESULTS_DIR)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without making changes')
    parser.add_argument('--all', action='store_true',
                        help='Compact all available experiment combinations')
    
    # Add hyperparameter arguments
    parser.add_argument('--threshold', type=float, default=None,
                        help='Threshold hyperparameter (required for deer and eat methods)')
    parser.add_argument('--alpha', type=float, default=None,
                        help='Alpha hyperparameter (required for think_or_not method)')
    parser.add_argument('--warmup-steps', type=int, default=None,
                        help='Warmup steps hyperparameter (required for eat method)')
    parser.add_argument('--entropy-decoding-steps', type=int, default=None,
                        help='Entropy decoding steps hyperparameter (required for eat method)')
    parser.add_argument('--entropy-rollouts', type=int, default=None,
                        help='Entropy rollouts hyperparameter (required for eat method)')
    parser.add_argument('--timescale', type=float, default=None,
                        help='Timescale hyperparameter (required for eat method)')
    parser.add_argument('--conf-threshold', type=float, default=None,
                        help='Confidence threshold (required for codestop methods)')
    parser.add_argument('--degen-threshold', type=float, default=None,
                        help='Degeneration score threshold hyperparameter (required for deer and codestop)')
    parser.add_argument('--K', type=int, default=None,
                        help='Number of reasoning steps to keep before truncation (required for fixed-rstep method)')
    parser.add_argument('--ramp-steps', type=int, default=None,
                        help='Number of steps to ramp deer threshold from ramp_min to conf_threshold (required for codestop method)')
    parser.add_argument('--ramp-min', type=float, default=None,
                        help='Initial (early) confidence threshold before ramping (required for codestop method)')
    parser.add_argument('--stop-word', type=str, default=None,
                        help='Stop word hyperparameter (e.g., Wait, Alternatively, newline)')
    parser.add_argument('--ewt', type=lambda x: (str(x).lower() == 'true'), default=None,
                        help='Require ending with think to stop early (for deer and codestop methods)')
    
    args = parser.parse_args()
    output_dir = args.output_dir

    if args.all:
        compact_all(output_dir, args.dry_run)
    else:
        # Validate that all required arguments are provided for single experiment
        if not all([args.model, args.dataset, args.method, args.max_new_tokens]):
            parser.error("--model, --dataset, --method, and -B are required unless --all is specified")
        
        # Build hyperparams dict and suffix
        hyperparams = {
            "threshold": args.threshold,
            "alpha": args.alpha,
            "warmup_steps": args.warmup_steps,
            "entropy_decoding_steps": args.entropy_decoding_steps,
            "entropy_rollouts": args.entropy_rollouts,
            "timescale": args.timescale,
            "conf_threshold": args.conf_threshold,
            "degen_threshold": args.degen_threshold,
            "K": args.K,
            "ramp_steps": args.ramp_steps,
            "ramp_min": args.ramp_min,
            "stop_word": args.stop_word,
            "ewt": args.ewt,
        }
        
        # Validate required hyperparameters for the selected method
        required_hyperparams = METHOD_HYPERPARAMS.get(args.method, {})
        for param_name, (param_type, param_desc) in required_hyperparams.items():
            if hyperparams.get(param_name) is None:
                parser.error(f"Method '{args.method}' requires --{param_name}: {param_desc}")
        
        hyperparams_suffix = build_hyperparams_suffix(args.method, hyperparams)
        compact_experiment(output_dir, args.model, args.dataset, args.method, args.max_new_tokens, hyperparams_suffix, args.dry_run)


if __name__ == "__main__":
    main()
