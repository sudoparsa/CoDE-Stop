# EAT: Entropy After </think> for reasoning model early exiting
# Based on: https://github.com/xidulu/EAT/tree/main

import numpy as np
import torch
from typing import Any

import transformers
from transformers.cache_utils import DynamicCache

from cache_utils import clone_cache

# --- Constants ---
EAT_PROMPT = "\n</think>\n The final answer is \\boxed"
ENTROPY_TEMPERATURE = 0.6
MAX_ANSWER_TOKENS = 100


def _ensure_batch_dim(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor has batch dimension [1, seq_len]."""
    return x.unsqueeze(0) if x.dim() == 1 else x


def _entropy(probabilities: np.ndarray, base: float = 2.0) -> float:
    """Compute entropy of a categorical distribution."""
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs) / np.log(base)))


def _numpy_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax with float64 for numerical stability."""
    x = x.astype(np.float64) - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def compute_entropy_ngram(
    model,
    tokenizer,
    context: torch.Tensor,
    new_reasoning_step: torch.Tensor,
    eat_prompt: torch.Tensor,
    context_cache: DynamicCache,
    *,
    entropy_rollouts: int = 10,
    entropy_decoding_steps: int = 20,
) -> tuple[float, int, DynamicCache]:
    """
    Compute n-gram entropy: N rollouts of K tokens each, cumulative entropy.
    Uses KV cache (CPU ↔ GPU) for memory efficiency.
    """
    assert isinstance(context, torch.Tensor) and isinstance(new_reasoning_step, torch.Tensor) and isinstance(eat_prompt, torch.Tensor)

    with torch.no_grad():
        context_ids = _ensure_batch_dim(context)
        new_reasoning_step_ids = _ensure_batch_dim(new_reasoning_step)
        eat_ids = _ensure_batch_dim(eat_prompt)
        full_prompt_ids = torch.cat([context_ids, eat_ids], dim=-1)

        # Update KV cache with new reasoning step
        outputs = model(input_ids=new_reasoning_step_ids.to(model.device), past_key_values=context_cache)
        del context_cache
        context_cache = outputs.past_key_values
        del outputs

        scores, work = [], 0
        for _ in range(entropy_rollouts):
            rollout_cache = clone_cache(context_cache)
            rollouts = model.generate(
                input_ids=full_prompt_ids.to(model.device),
                attention_mask=torch.ones_like(full_prompt_ids).to(model.device),
                past_key_values=rollout_cache,
                max_new_tokens=entropy_decoding_steps,
                do_sample=True,
                temperature=ENTROPY_TEMPERATURE,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            scores_np = torch.stack(list(rollouts.scores)).squeeze().detach().cpu().numpy()
            work += len(rollouts["sequences"][0]) - full_prompt_ids.shape[1]

            if scores_np.ndim == 1:
                scores_np = np.expand_dims(scores_np, axis=0)

            skip = entropy_decoding_steps != 1 and (scores_np.ndim == 0 or scores_np.shape[0] != entropy_decoding_steps)
            if not skip:
                scores.append(scores_np)

            del rollout_cache, rollouts
        
        if not scores:
            return 0.0, work, context_cache
        
        scores = np.array(scores)
        probs = _numpy_softmax(scores, axis=-1)
        step_entropies = np.apply_along_axis(_entropy, -1, probs)
        cumsum_entropy = np.cumsum(step_entropies, axis=-1)
        result = cumsum_entropy.mean(axis=0)
        return float(result[-1] if len(result) > 0 else 0.0), work, context_cache


def compute_entropy_after_think(
    model, tokenizer, partial_answer, new_reasoning_step, eat_prompt, context_cache,
    *, entropy_rollouts: int = 10, entropy_decoding_steps: int = 20,
) -> tuple[float, int, DynamicCache]:
    """Compute entropy after </think> using n-gram method."""
    return compute_entropy_ngram(
        model, tokenizer, partial_answer, new_reasoning_step, eat_prompt, context_cache,
        entropy_rollouts=entropy_rollouts, entropy_decoding_steps=entropy_decoding_steps,
    )


def exponential_moving_variance(entropy: np.ndarray, timescale: float) -> np.ndarray:
    """
    Compute exponential moving variance of entropy values.
    Uses EMA with given timescale to track variance in entropy.
    """
    alpha = 1.0 / timescale
    ema = np.zeros_like(entropy)
    ema[0] = entropy[0]
    
    for i in range(1, len(entropy)):
        ema[i] = alpha * entropy[i] + (1 - alpha) * ema[i-1]
    
    ema_var = np.zeros_like(entropy)
    for i in range(1, len(entropy)):
        diff = entropy[i] - ema[i-1]
        ema_var[i] = (1 - alpha) * ema_var[i-1] + alpha * diff * diff
    
    return ema_var


def choose_early_stop_point(
    entropy: np.ndarray, timescale: float, threshold: float, min_distance: int = 25
) -> int:
    """Return index where EMA variance drops below threshold, or -1 if not found."""
    if min_distance > len(entropy):
        return -1
    ema_var = exponential_moving_variance(entropy, timescale)
    for i in range(min_distance, len(ema_var)):
        if ema_var[i] < threshold:
            return i
    return -1


def _parse_reasoning_steps(
    sample_response: str, tokenizer, model
) -> tuple[str, list[str], torch.Tensor | None, torch.Tensor] | None:
    """Parse <think>...</think> format. Returns (header, steps, header_ids, eat_prompt_ids) or None."""
    model_name = getattr(tokenizer, "name_or_path", "") or getattr(model, "name_or_path", "")
    is_deepseek = "deepseek" in model_name.lower()

    if "</think>" not in sample_response:
        if is_deepseek:
            header = ''
            reasoning_steps = sample_response.split("\n\n")
        else:
            header = sample_response.split("<think>")[0] + "<think>\n"
            if '<think>' in sample_response:
                reasoning_steps = sample_response.split("<think>")[1].split("\n\n") if sample_response.split("<think>")[1] else []
            else:
                reasoning_steps = sample_response.split("\n\n") if sample_response else []
    else:
        if is_deepseek:
            before_think = sample_response.split("</think>")[0]
            header = ''
            reasoning_steps = before_think.split("\n\n")
        else:
            before_think = sample_response.split("</think>")[0]
            header = before_think.split("<think>")[0] + "<think>\n"
            if '<think>' in before_think:
                reasoning_content = before_think.split("<think>")[1] if "<think>" in before_think else ""
                reasoning_steps = reasoning_content.split("\n\n") if reasoning_content else []
            else:
                reasoning_steps = before_think.split("\n\n") if before_think else []
    
    if is_deepseek:
        reasoning_steps[0] = reasoning_steps[0].replace("\n", "")
        reasoning_steps[-1] = reasoning_steps[-1].replace("\n", "")
    else:
        reasoning_steps[0] = reasoning_steps[0][1:] if reasoning_steps[0] else ""

    header_ids = tokenizer(header, return_tensors="pt", add_special_tokens=False)["input_ids"] if header else None
    eat_prompt_ids = tokenizer(EAT_PROMPT, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return header, reasoning_steps, header_ids, eat_prompt_ids


def _build_result(
    response: str, full_response: str, messages: list, entropy_values: list,
    dict_values: list, stop_idx: int, num_steps: int, response_tokens: int,
    work: int, stopped_early: bool,
) -> dict[str, Any]:
    """Build standard method_eat result dict."""
    return {
        "response": response,
        "full_response": full_response,
        "messages": messages,
        "entropy_values": entropy_values,
        "dict_values": dict_values,
        "stop_idx": stop_idx,
        "num_reasoning_steps": num_steps,
        "response_tokens": response_tokens,
        "work": work,
        "stopped_early": stopped_early,
    }


def method_eat(
    model,
    tokenizer,
    sample: dict[str, Any],
    B: int,
    sample_response: dict[str, Any],
    *,
    threshold: float = 2.0,
    warmup_steps: int = 50,
    entropy_decoding_steps: int = 20,
    entropy_rollouts: int = 10,
    timescale: float = 10.0,
) -> dict[str, Any]:
    """
    EAT: Entropy After </think> - post-hoc early stopping.
    https://github.com/xidulu/EAT/blob/main/generate_answer_rollouts.py
    """
    question = sample["question"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    messages = [{"role": "user", "content": question}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages

    sample_response_str = sample_response['method_output']['response']

    with torch.no_grad():
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            add_generation_prompt=True,
            return_tensors="pt",
            tokenize=True,
        )
        if transformers.__version__.split('.')[0] == '5' and hasattr(prompt_ids, 'input_ids'): prompt_ids = prompt_ids['input_ids'] # change in apply_chat_template for transformersv5

        parsed = _parse_reasoning_steps(sample_response_str, tokenizer, model)
        if parsed is None:
            n_tokens = len(tokenizer(sample_response_str)["input_ids"])
            return _build_result(
                sample_response_str, sample_response_str, messages,
                [], [], -1, 0, n_tokens, n_tokens, False,
            )

        header, reasoning_steps, header_ids, eat_prompt_ids = parsed
        reasoning_splitter = "\n\n"
        splitter_ids = tokenizer(reasoning_splitter, return_tensors="pt", add_special_tokens=False)["input_ids"]
        step_ids_list = [
            tokenizer(step, return_tensors="pt", add_special_tokens=False)["input_ids"]
            for step in reasoning_steps
        ]

        # Build initial context and KV cache
        if header_ids is not None:
            partial_answer_ids = torch.cat([prompt_ids, header_ids], dim=1)
        else:
            partial_answer_ids = prompt_ids
        context_cache = DynamicCache()
        outputs = model(input_ids=partial_answer_ids.to(model.device), past_key_values=context_cache)
        del outputs
        # torch.cuda.empty_cache()

        entropy_values, dict_values, work = [], [], []
        for i in range(len(reasoning_steps)):
            new_step_ids = (
                torch.cat([step_ids_list[i], splitter_ids], dim=1)
                if i < len(reasoning_steps) - 1 else step_ids_list[i]
            )
            if not new_step_ids.numel():
                continue
            partial_answer_ids = torch.cat([partial_answer_ids, new_step_ids], dim=1)

            ent, work_ent, context_cache = compute_entropy_after_think(
                model, tokenizer, partial_answer_ids, new_step_ids, eat_prompt_ids, context_cache,
                entropy_rollouts=entropy_rollouts, entropy_decoding_steps=entropy_decoding_steps,
            )
            entropy_values.append(ent)
            dict_values.append({"Step": i, "Entropy": ent, "Reasoning step": reasoning_steps[i]})
            work.append(work_ent)

        stop_idx = choose_early_stop_point(np.array(entropy_values), timescale, threshold, warmup_steps)

        if stop_idx >= 0:
            work = sum(work[: stop_idx + 1])
            reasoning_to_use = header + reasoning_splitter.join(reasoning_steps[: stop_idx + 1]) + EAT_PROMPT
            prompt_with_reasoning = torch.cat([
                prompt_ids,
                tokenizer(reasoning_to_use, return_tensors="pt", add_special_tokens=False)["input_ids"],
            ], dim=1).to(model.device)
            gen = model.generate(
                prompt_with_reasoning,
                attention_mask=torch.ones_like(prompt_with_reasoning),
                max_new_tokens=MAX_ANSWER_TOKENS,
                do_sample=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen["sequences"][0][prompt_with_reasoning.shape[1]:]
            work += len(new_tokens)
            final_answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
            final_output = reasoning_to_use + final_answer
        else:
            final_output = sample_response_str
            work = sum(work)

        response_tokens = len(tokenizer.encode(final_output))
        work += response_tokens
        # torch.cuda.empty_cache()

        return _build_result(
            final_output, sample_response_str, messages,
            entropy_values, dict_values, stop_idx, len(reasoning_steps),
            response_tokens, work, stop_idx >= 0,
        )

