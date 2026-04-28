import torch
import time
from typing import List, Tuple, Any
from transformers.cache_utils import DynamicCache
import nltk

from env_vars import NLTK_CACHE_DIR
from cache_utils import clone_cache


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


def calculate_entropy(probs: torch.Tensor) -> float:
    if probs.sum() == 0: return 0.0
    normalized = probs / probs.sum()
    return (-normalized * torch.log(normalized + 1e-10)).sum().item()


def beam_search(model, tokenizer, prompt_input_ids, past_key_values, max_steps: int, top_k: int) -> Tuple[List[Tuple[List[int], float]], int]:
    beam: List[Tuple[List[int], float]] = [([], 1.0)]
    completed_seq: List[Tuple[List[int], float]] = []
    work = 0
    for _ in range(max_steps):
        new_beam = []
        for partial_seq, prob in beam:
            work += 1
            # Generate next tokens
            input_ids = torch.tensor([prompt_input_ids + partial_seq]).to(model.device)
            outputs = model(input_ids, past_key_values=clone_cache(past_key_values), num_logits_to_keep=1)
            next_probs = torch.softmax(outputs.logits[0, -1], dim=-1)
            del input_ids, outputs
            # Get top-k tokens
            top_k_probs, top_k_indices = torch.topk(next_probs, top_k)
            # Add new sequences to beam
            for i in range(top_k):
                new_seq = partial_seq + [top_k_indices[i].item()]
                new_prob = prob * top_k_probs[i].item()
                if '}' in tokenizer.decode([top_k_indices[i].item()]): # TODO: change if using lcb
                    completed_seq.append((new_seq, new_prob))
                else:
                    new_beam.append((new_seq, new_prob))
            del next_probs, top_k_probs, top_k_indices
        # Keep only the best top_k sequences
        new_beam.sort(key=lambda x: x[1], reverse=True)
        beam = new_beam[:top_k]
    
    completed_seq.sort(key=lambda x: x[1], reverse=True)
    return completed_seq[:top_k], work



def method_think_or_not(model, tokenizer, sample: dict[str, Any], B: int, sample_response: dict[str, Any], alpha: float) -> dict[str, Any]:
    messages = [{'role': 'user', 'content': sample['question'] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    trial_answer_ids = tokenizer.encode('\n</think>\nThe correct answer is: \\boxed{', add_special_tokens=False)

    past_key_values = DynamicCache()
    cum_reasoning_str = ''
    cum_reasoning_ids = []
    first_time = True
    prob_checks = []
    consistency_threshold = alpha / (torch.e * torch.log(torch.tensor(2.0))).item()

    # sentences = nltk.sent_tokenize(sample_response['method_output']['response'].split('</think>')[0])
    sentences = sample_response['method_output']['response'].split('</think>')[0].split('\n\n')
    for sent in sentences:
        cum_reasoning_str += ('' if first_time else '\n\n') + sent
        
        # Extend KV cache to include sentence
        input_ids = tokenizer.encode(sent, add_special_tokens=False)
        if len(input_ids) == 0: continue
        if first_time:
            input_ids = tokenizer.encode(prompt_text) + input_ids
            first_time = False
        cum_reasoning_ids.extend(input_ids)
        with torch.no_grad():
            # Move cache to GPU for forward pass
            outputs = model(
                input_ids=torch.tensor(input_ids).unsqueeze(0).to(model.device),
                past_key_values=past_key_values, num_logits_to_keep=1
            )
            # Move updated cache back to CPU to save GPU memory
            del past_key_values
            past_key_values = outputs['past_key_values']
        del outputs
        torch.cuda.empty_cache()

        # Obtain entropy of trial answers
        beam_start_time = time.time()
        beams, trial_work = beam_search(model, tokenizer, trial_answer_ids, past_key_values, max_steps=10, top_k=5)
        beam_time = time.time() - beam_start_time
        entropy = calculate_entropy(torch.tensor([prob for _, prob in beams]))
        prob_checks.append({
            'beams': beams,
            'entropy': entropy,
            'work': trial_work,
            'beam_time': beam_time,
        })

        if entropy <= consistency_threshold:
            input_ids = torch.tensor(cum_reasoning_ids + trial_answer_ids).unsqueeze(0).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    pad_token_id=tokenizer.eos_token_id,
                    max_new_tokens=50,
                    do_sample=True,
                    return_dict_in_generate=True, 
                    # past_key_values=cache_to_device(past_key_values, 'cuda'),
                )
            generated_ids = outputs.sequences[0][len(cum_reasoning_ids + trial_answer_ids):]
            response = cum_reasoning_str + tokenizer.decode(trial_answer_ids + generated_ids.tolist(), skip_special_tokens=True)
            response_tokens = len(generated_ids) + len(cum_reasoning_ids) - len(tokenizer.encode(prompt_text, add_special_tokens=False))
            work = response_tokens + sum(prob_check['work'] for prob_check in prob_checks)
            
            return {
                'response': response,
                'response_tokens': response_tokens,
                'work': work,
                'prob_checks': prob_checks,
                'stopped_early': True,
                'consistency_threshold': consistency_threshold,
                'alpha': alpha,
            }
    
    resp_tokens = len(tokenizer.encode(sample_response['method_output']['response']))
    return {
        'response': sample_response['method_output']['response'],
        'response_tokens': resp_tokens,
        'work': resp_tokens + sum(prob_check['work'] for prob_check in prob_checks),
        'prob_checks': prob_checks,
        'stopped_early': False,
        'consistency_threshold': consistency_threshold,
        'alpha': alpha,
    }
