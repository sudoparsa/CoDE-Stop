import torch
import argparse
import functools
import json
import os
from typing import Any, Callable
from math_verify import parse, verify
import nltk
import openai

from models import get_model_and_tokenizer, MODEL_REGISTRY
from dataset_loader import get_dataset, DATASET_REGISTRY
from env_vars import RESULTS_DIR, NLTK_CACHE_DIR, OPENAI_API_KEY
from llm_eval import validate_answer_llm, extract_post_thinking, EQUALITY_TEMPLATE, validate_answer_multiple_choice
from method_deer import method_deer
from method_ansconv_boost import method_ansconv_boost
from method_ansconv_consistency import method_ansconv_consistency
from method_think_or_not import method_think_or_not
from method_eat import method_eat
from method_codestop import method_codestop
from method_wheels import method_wheels
from method_prompts import method_step_by_step, method_budget_prompt, method_chain_of_draft, method_nothinking


if NLTK_CACHE_DIR is not None:
    if NLTK_CACHE_DIR not in nltk.data.path:
        nltk.data.path.append(NLTK_CACHE_DIR)
        print(f"ADDED NLTK CACHE DIR: {NLTK_CACHE_DIR}")
else:
    print("NO NLTK CACHE DIR SET")

# Download punkt tokenizer if not already available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', download_dir=NLTK_CACHE_DIR)


def validate_answer_math_verify(response: str, ground_truth: str) -> dict[str, Any]:
    """
    Validate the model's answer against the ground truth using math_verify.

    Extracts the post-thinking part of the response, parses both the prediction
    and ground truth using math_verify, and compares them.

    Returns a dictionary with validation details.
    """
    post_thinking = extract_post_thinking(response)
    
    try:
        parsed_pred = parse(post_thinking)
    except Exception as e:
        parsed_pred = []
        pred_parse_error = str(e)
    else:
        pred_parse_error = None
    
    try:
        parsed_gold = parse(ground_truth)
    except Exception as e:
        parsed_gold = []
        gold_parse_error = str(e)
    else:
        gold_parse_error = None
    
    # Verify if the answers match
    is_correct = False
    verify_error = None
    if parsed_pred and parsed_gold:
        try:
            is_correct = verify(parsed_gold, parsed_pred, timeout_seconds=5)
        except Exception as e:
            verify_error = str(e)
    
    return {
        "post_thinking": post_thinking,
        "parsed_pred": [str(p) for p in parsed_pred] if parsed_pred else [],
        "parsed_gold": [str(g) for g in parsed_gold] if parsed_gold else [],
        "is_correct": is_correct,
        "pred_parse_error": pred_parse_error,
        "gold_parse_error": gold_parse_error,
        "verify_error": verify_error,
    }



def generic_forceans(model, tokenizer, sample: dict[str, Any], B: int, sample_response: dict[str, Any]) -> dict[str, Any]:
    sample_response_ids = tokenizer.encode(sample_response['method_output']['response'])
    
    # We leave more room for code generation compared to single-number math answers
    min_tokens_left = 300 if sample.get("is_lcb") else 50
    if len(sample_response_ids) < B - min_tokens_left:
        # print(f"unchanging response tokens: {sample_response['method_output']['response_tokens']=} -> {len(tokenizer.encode(sample_response['method_output']['response']))}")
        return {
            "response": sample_response['method_output']['response'],
            "response_tokens": len(sample_response_ids),
            "work": len(sample_response_ids),
            "remainder": '',
            "remainder_tokens": 0,
            "final_part": '',
            'forced': False
        }

    sentences = nltk.sent_tokenize(sample_response['method_output']['response'])
    if len(sentences) == 1:
        sentences = sample_response['method_output']['response'].split('\n\n')
    while sentences:
        remainder = ' '.join(sentences)
        remainder_tokens = tokenizer.encode(remainder)
        tokens_left = B - len(remainder_tokens)
        if tokens_left >= min_tokens_left:
            break
        sentences = sentences[:-1]
    
    stop_think_token_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    if stop_think_token_id not in remainder_tokens:
        remainder += "\n</think>"
        
    if sample.get('is_lcb'):
        remainder += "\n\n**Final Answer**\nThe final code is:\n```python\n"
    else:
        remainder += "\n\n**Final Answer**\nThe final answer is: \\boxed{"
        
    messages = sample_response['method_output']['messages']
    question_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = question_prompt + remainder
    
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    gen_kwargs = {
        "max_new_tokens": tokens_left,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": True,
    }
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    final_part = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    
    # Combine remainder with the generated final part
    full_response = remainder + final_part
    response_tokens = len(remainder_tokens) + len(tokenizer.encode(final_part))
    
    return {
        "response": full_response,
        "response_tokens": response_tokens,
        "work": response_tokens,
        "remainder": remainder,
        "remainder_tokens": len(remainder_tokens),
        "final_part": final_part,
        'forced': True
    }






def method_fixed_rstep(model, tokenizer, sample: dict[str, Any], B: int, sample_response: dict[str, Any], K: int) -> dict[str, Any]:
    """
    Truncate reasoning after K steps. Steps are separated by '\n\n' (before </think>). If less than K steps, return original sample trace.
    If K or more, truncate and force model to provide final answer.
    """
    stop_tokens = tokenizer("Wait", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    sample_response_ids = tokenizer(sample_response['method_output']['response'].split('</think>')[0])["input_ids"]
    stop_token_idxs = list(i for i, tok in enumerate(sample_response_ids) if tok in stop_tokens)

    if len(stop_token_idxs) < K:
        return {
            "response": sample_response['method_output']['response'],
            "response_tokens": sample_response['method_output']['response_tokens'],
            "work": sample_response['method_output']['work'],
            "truncated": False,
            "K": K,
        }

    # Truncate to K steps
    truncated_reasoning_ids = sample_response_ids[:stop_token_idxs[K-1]]
    truncated_reasoning = tokenizer.decode(truncated_reasoning_ids, skip_special_tokens=True)

    # Build prompt to force model to finish answer
    messages = sample_response['method_output']['messages']
    question_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if sample.get('is_lcb'):
        prompt = question_prompt + truncated_reasoning + "\n</think>\n\n**Final Answer**\nThe final code is:\n```python\n"
    else:
        prompt = question_prompt + truncated_reasoning + "\n</think>\n\n**Final Answer**\nThe final answer is: \\boxed{"

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    gen_kwargs = {
        "max_new_tokens": 300 if sample.get("is_lcb") else 50,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": True,
    }
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    
    final_part = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    full_response = prompt[len(question_prompt):] + final_part
    response_tokens = len(tokenizer.encode(full_response))

    return {
        "response": full_response,
        "response_tokens": response_tokens,
        "work": response_tokens,
        "truncated": True,
        "K": K,
        "final_part": final_part,
    }


# Registry of stop words for reasoning chunk separation
STOP_WORDS_REGISTRY: dict[str, str] = {
    "Wait": "Wait",
    "Alternatively": "Alternatively",
    "newline": "\n\n",
}

# Registry of inference methods
METHOD_REGISTRY: dict[str, Callable] = {
    "step-by-step": method_step_by_step,
    "step-by-step-forceans": generic_forceans,
    "budget-prompt": method_budget_prompt,
    "budget-prompt-forceans": generic_forceans,
    "chain-of-draft": method_chain_of_draft,
    "chain-of-draft-forceans": generic_forceans,
    "nothinking": method_nothinking,
    "nothinking-forceans": generic_forceans,
    "deer": method_deer,
    "deer_cod": method_deer,
    "deer_budget": method_deer,
    "deer_nothinking": method_deer,
    "ansconv_boost": method_ansconv_boost,
    "ansconv_consistency": method_ansconv_consistency,
    "think_or_not": method_think_or_not,
    "eat": method_eat,
    "codestop": method_codestop,
    "codestop_cod": method_codestop,
    "codestop_budget": method_codestop,
    "codestop_nothinking": method_codestop,
    "wheels": method_wheels,
    "fixed-rstep": method_fixed_rstep,
}

# Registry of required hyperparameters for each method
# Each entry maps method name to a dict of {hyperparam_name: (type, description)}
METHOD_HYPERPARAMS: dict[str, dict[str, tuple[type, str]]] = {
    "step-by-step": {},
    "step-by-step-forceans": {},
    "budget-prompt": {},
    "budget-prompt-forceans": {},
    "chain-of-draft": {},
    "chain-of-draft-forceans": {},
    "nothinking": {},
    "nothinking-forceans": {},
    "deer": {
        "threshold": (float, "Threshold for DEER method (e.g., 0.95)"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending with think to stop early"),
    },
    "deer_cod": {
        "threshold": (float, "Threshold for DEER method (e.g., 0.95)"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending with think to stop early"),
    },
    "deer_budget": {
        "threshold": (float, "Threshold for DEER method (e.g., 0.95)"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending with think to stop early"),
    },
    "deer_nothinking": {
        "threshold": (float, "Threshold for DEER method (e.g., 0.95)"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending with think to stop early"),
    },
    "ansconv_boost": {},
    "ansconv_consistency": {},
    "think_or_not": {
        "alpha": (float, "Alpha hyperparameter for think_or_not method"),
    },
    "eat": {
        "threshold": (float, "Threshold for EAT method (e.g., 2.0)"),
        "warmup_steps": (int, "Number of warmup steps for EAT method (e.g., 25)"),
        "entropy_decoding_steps": (int, "Number of entropy decoding steps for EAT method (e.g., 20)"),
        "entropy_rollouts": (int, "Number of entropy rollout steps for EAT method (e.g., 10)"),
        "timescale": (float, "Timescale for EAT method (e.g., 10.0)"),
    },
    "codestop": {
        "conf_threshold": (float, "Confidence threshold for early stopping"),
        "degen_threshold": (float, "Degeneration score threshold for early stopping"),
        "ramp_steps": (int, "Number of steps to ramp confidence threshold from ramp_min to ramp_max=conf_threshold"),
        "ramp_min": (float, "Initial (early) confidence threshold for ramping"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending trial answer with </think> to stop early (recommended for Qwen3)"),
    },
    "codestop_cod": {
        "conf_threshold": (float, "Confidence threshold for early stopping"),
        "degen_threshold": (float, "Degeneration score threshold for early stopping"),
        "ramp_steps": (int, "Number of steps to ramp confidence threshold from ramp_min to ramp_max=conf_threshold"),
        "ramp_min": (float, "Initial (early) confidence threshold for ramping"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending trial answer with </think> to stop early (recommended for Qwen3)"),
    },
    "codestop_budget": {
        "conf_threshold": (float, "Confidence threshold for early stopping"),
        "degen_threshold": (float, "Degeneration score threshold for early stopping"),
        "ramp_steps": (int, "Number of steps to ramp confidence threshold from ramp_min to ramp_max=conf_threshold"),
        "ramp_min": (float, "Initial (early) confidence threshold for ramping"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending trial answer with </think> to stop early (recommended for Qwen3)"),
    },
    "codestop_nothinking": {
        "conf_threshold": (float, "Confidence threshold for early stopping"),
        "degen_threshold": (float, "Degeneration score threshold for early stopping"),
        "ramp_steps": (int, "Number of steps to ramp confidence threshold from ramp_min to ramp_max=conf_threshold"),
        "ramp_min": (float, "Initial (early) confidence threshold for ramping"),
        "stop_word": (str, "Stop word for reasoning chunks (e.g., Wait, Alternatively, newline)"),
        "ewt": (bool, "Require ending trial answer with </think> to stop early (recommended for Qwen3)"),
    },
    "wheels": {},
    "fixed-rstep": {
        "K": (int, "Number of reasoning steps to keep before truncation")
    },
}

# Registry mapping dataset name to the appropriate answer validation function.
# aime uses symbolic math_verify; math500 and gsm1k use LLM-as-judge evaluation.
# gpqad uses letter extraction for multiple-choice answer comparison.
VALIDATION_REGISTRY: dict[str, Callable] = {
    "aime": validate_answer_math_verify,
    "math500": validate_answer_llm,
    "gsm1k": validate_answer_llm,
    "gsm8k": validate_answer_llm,
    "gpqad": validate_answer_multiple_choice,
}

# Registry of methods that require a sample response from another method's cache
# Maps method name to the method it depends on
METHOD_DEPENDENCIES: dict[str, str] = {
    "deer": "step-by-step-forceans",
    "eat": "step-by-step-forceans",
    "ansconv_consistency": "step-by-step-forceans",
    "step-by-step-forceans": "step-by-step",
    "think_or_not": "step-by-step-forceans",
    "codestop": "step-by-step-forceans",
    "codestop_cod": "chain-of-draft-forceans",
    "codestop_budget": "budget-prompt-forceans",
    "codestop_nothinking": "nothinking-forceans",
    "wheels": "step-by-step-forceans",
    "budget-prompt-forceans": "budget-prompt",
    "chain-of-draft-forceans": "chain-of-draft",
    "deer_cod": "chain-of-draft-forceans",
    "deer_budget": "budget-prompt-forceans",
    "deer_nothinking": "nothinking-forceans",
    "nothinking-forceans": "nothinking",
    "fixed-rstep": "step-by-step-forceans",
}


def build_hyperparams_suffix(method: str, hyperparams: dict[str, Any]) -> str:
    """
    Build a filename suffix string from hyperparameters.
    Example: for deer with threshold=0.95, returns "_threshold0.95"
    """
    required = METHOD_HYPERPARAMS.get(method, {})
    if not required:
        return ""
    parts = []
    for param_name in sorted(required.keys()):
        value = hyperparams.get(param_name)
        param_name_dash = param_name.replace('_', '-')
        if value is not None:
            parts.append(f"_{param_name_dash}{value}")
    return "".join(parts)


def collect_processed_keys(output_dir: str, model: str, dataset: str, method: str, B: int, hyperparams_suffix: str = "") -> set:
    """
    Collect all processed (sample_idx, rollout_idx) pairs from all chunk files
    for a given model/dataset/method/B/hyperparams combination.
    """
    import glob
    pattern = os.path.join(output_dir, f"inference_{model}_{dataset}_{method}_B{B}{hyperparams_suffix}_chunk*.jsonl")
    processed_keys = set()
    
    for filepath in glob.glob(pattern):
        with open(filepath, 'r') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    processed_keys.add((obj['sample_idx'], obj['rollout_idx']))
                except json.JSONDecodeError:
                    continue
    
    return processed_keys


def load_method_cache(output_dir: str, model: str, dataset: str, method: str, B: int, hyperparams_suffix: str = "") -> dict[tuple[int, int], str]:
    """
    Load method results from cache files.
    Returns a dict mapping (sample_idx, rollout_idx) to the response string.
    
    Args:
        output_dir: Directory containing the cache files
        model: Model name
        dataset: Dataset name
        method: Method name to load cache for
        B: Token budget
        hyperparams_suffix: Optional hyperparameters suffix for the cached method
    """
    import glob
    pattern = os.path.join(output_dir, f"inference_{model}_{dataset}_{method}_B{B}{hyperparams_suffix}_chunk*.jsonl")
    cache = {}
    
    for filepath in glob.glob(pattern):
        with open(filepath, 'r') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    cache[(obj['sample_idx'], obj['rollout_idx'])] = obj
                except (json.JSONDecodeError, KeyError):
                    continue
    
    return cache


def main():
    parser = argparse.ArgumentParser(description="Run inference on reasoning benchmarks")
    parser.add_argument('--model', type=str, required=True, 
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Name of the model to use')
    parser.add_argument('--dataset', type=str, required=True, 
                        choices=list(DATASET_REGISTRY.keys()),
                        help='Name of the dataset to use')
    parser.add_argument('--method', type=str, required=True,
                        choices=list(METHOD_REGISTRY.keys()),
                        help='Inference method to use')
    parser.add_argument('--num-chunks', type=int, required=True,
                        help='Total number of chunks to split the dataset into')
    parser.add_argument('--chunk-idx', type=int, required=True,
                        help='Index of the current chunk (0-indexed)')
    parser.add_argument('--max-new-tokens', '-B', type=int, required=True,
                        help='Maximum number of new tokens to generate')
    parser.add_argument('--num-rollouts', '-N', type=int, required=True,
                        help='Number of rollouts (inference runs) per sample')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save results (default: RESULTS_DIR)')
    
    # Add hyperparameter arguments for all methods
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
                        help='Confidence threshold hyperparameter (required for deer)')
    parser.add_argument('--degen-threshold', type=float, default=None,
                        help='Degeneration score threshold hyperparameter (required for deer and codestop)')
    parser.add_argument('--K', type=int, default=None,
                        help='Number of reasoning steps to keep before truncation (required for fixed-rstep method)')
    parser.add_argument('--ramp-steps', type=int, default=None,
                        help='Number of steps to ramp deer threshold from ramp_min to conf_threshold (required for codestop method)')
    parser.add_argument('--ramp-min', type=float, default=None,
                        help='Initial (early) confidence threshold before ramping (required for codestop method)')
    parser.add_argument('--stop-word', type=str, default=None,
                        help='Stop word key from registry (e.g., Wait, Alternatively, newline)')
    parser.add_argument('--ewt', type=lambda x: (str(x).lower() == 'true'), default=None,
                        help='Require ending with think to stop early (for deer and codestop methods)')
    parser.add_argument('--cp-cache', type=lambda x: (str(x).lower() == 'true'), default=True,
                        help='Whether to copy/reuse KV cache (for deer method). Default: True')
    parser.add_argument('--eval-model', type=str, default='gpt-4o-mini',
                        help='OpenAI model for LLM-based answer evaluation (default: gpt-4o-mini)')
    parser.add_argument('--eval-system-prompt-file', type=str, default=None,
                        help='Path to system prompt file for LLM evaluation (uses built-in default if not specified)')

    args = parser.parse_args()
    
    # Collect hyperparameters from args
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

    # Validate stop_word registry key exists (but keep the key for suffix building)
    if hyperparams.get("stop_word") is not None:
        stop_word_key = hyperparams["stop_word"]
        if stop_word_key not in STOP_WORDS_REGISTRY:
            parser.error(f"Stop word '{stop_word_key}' not in registry. Available: {list(STOP_WORDS_REGISTRY.keys())}")

    # Set up validation function based on dataset
    validate_fn_base = VALIDATION_REGISTRY[args.dataset]
    if validate_fn_base is validate_answer_llm:
        llm_client = openai.OpenAI(api_key=OPENAI_API_KEY)
        eval_system_prompt = EQUALITY_TEMPLATE
        if args.eval_system_prompt_file:
            with open(args.eval_system_prompt_file) as sp_f:
                eval_system_prompt = sp_f.read().strip()
        validate_fn = functools.partial(
            validate_answer_llm,
            client=llm_client,
            model=args.eval_model,
            template=eval_system_prompt,
        )
        print(f"Using LLM evaluation with model: {args.eval_model}")
    else:
        validate_fn = validate_fn_base

    num_chunks = args.num_chunks
    chunk_idx = args.chunk_idx
    B = args.max_new_tokens
    N = args.num_rollouts
    method_fn = METHOD_REGISTRY[args.method]
    if chunk_idx < 0 or chunk_idx >= num_chunks:
        raise ValueError(f"Chunk index {chunk_idx} must be in range [0, {num_chunks - 1}]")

    # Build hyperparameters suffix for filenames
    hyperparams_suffix = build_hyperparams_suffix(args.method, hyperparams)

    # Set up output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    dataset = get_dataset(args.dataset)
    print(f"Dataset loaded. Total samples: {len(dataset)}")

    # Load model
    print(f"Loading model: {args.model}...")
    model, tokenizer = get_model_and_tokenizer(args.model, device="auto")
    print(f"Model loaded on device: {next(model.parameters()).device}")

    # Calculate start and end indices for this chunk
    total_samples = len(dataset)
    samples_per_chunk = total_samples // num_chunks
    remainder = total_samples % num_chunks
    start_idx = chunk_idx * samples_per_chunk + min(chunk_idx, remainder)
    end_idx = start_idx + samples_per_chunk + (1 if chunk_idx < remainder else 0)
    print(f"Chunk {chunk_idx}/{num_chunks}: Processing samples {start_idx} to {end_idx - 1} ({end_idx - start_idx} samples)")

    output_file = os.path.join(
        output_dir, 
        f"inference_{args.model}_{args.dataset}_{args.method}_B{B}{hyperparams_suffix}_chunk{chunk_idx}.jsonl"
    )
    processed_keys = collect_processed_keys(output_dir, args.model, args.dataset, args.method, B, hyperparams_suffix)
    print(f"Found {len(processed_keys)} already processed (sample, rollout) pairs across all chunks")

    # Load dependency method cache if this method requires sample responses from another method
    dependency_cache = {}
    dependency_method = METHOD_DEPENDENCIES.get(args.method)
    if dependency_method:
        # For now, we assume the dependency method has no hyperparams suffix
        # This can be extended later to support dependencies with hyperparams
        dependency_cache = load_method_cache(output_dir, args.model, args.dataset, dependency_method, B)
        print(f"Loaded {len(dependency_cache)} {dependency_method} responses from cache")
        if not dependency_cache:
            raise RuntimeError(
                f"Method '{args.method}' requires '{dependency_method}' cache but no cache found. "
                f"Run {dependency_method} method first for model={args.model}, dataset={args.dataset}, B={B}"
            )

    with open(output_file, 'a') as f:
        for sample_idx in range(start_idx, end_idx):
            sample = dataset[sample_idx]
            
            for rollout_idx in range(N):
                if (sample_idx, rollout_idx) in processed_keys:
                    continue
                
                # Prepare hyperparameters for method call (translate stop_word registry key to actual string)
                method_hyperparams = {}
                for k, v in hyperparams.items():
                    if v is not None:
                        if k == "stop_word":
                            # Translate registry key to actual string
                            method_hyperparams[k] = STOP_WORDS_REGISTRY[v]
                        else:
                            method_hyperparams[k] = v
                
                if 'deer' in args.method or "codestop" in args.method or args.method in ["ansconv_consistency", "wheels"]:
                    method_hyperparams["cp_cache"] = args.cp_cache
                
                # Pass sample_response for methods that depend on another method
                if dependency_method:
                    cache_key = (sample_idx, rollout_idx)
                    if cache_key not in dependency_cache:
                        print(f"Warning: No {dependency_method} cache for sample_idx={sample_idx}, rollout_idx={rollout_idx}, skipping")
                        continue
                    sample_response = dependency_cache[cache_key]
                    method_output = method_fn(model, tokenizer, sample, B, sample_response=sample_response, **method_hyperparams)
                else:
                    method_output = method_fn(model, tokenizer, sample, B, **method_hyperparams)
                
                validation = validate_fn(method_output["response"], sample["answer"])
                result = {
                    "sample_idx": sample_idx,
                    "rollout_idx": rollout_idx,
                    "method": args.method,
                    "model": args.model,
                    "dataset": args.dataset,
                    "B": B,
                    "hyperparams": {k: v for k, v in hyperparams.items() if v is not None},
                    "method_output": method_output,
                    "validation": validation,
                    "sample": sample
                }
                f.write(json.dumps(result) + '\n')
                f.flush()
            
            # Progress logging
            samples_done = sample_idx - start_idx + 1
            if samples_done % 10 == 0:
                print(f"Processed {samples_done}/{end_idx - start_idx} samples")

    print(f"Results written to {output_file}")


if __name__ == "__main__":
    main()
