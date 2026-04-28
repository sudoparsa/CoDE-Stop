import re
import torch
import nltk
from typing import Any
from math_verify import parse, verify
from copy import deepcopy
import transformers
from transformers.cache_utils import DynamicCache
from cache_utils import clone_cache

from env_vars import NLTK_CACHE_DIR
from models import generate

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


def method_ansconv_consistency(
    model, 
    tokenizer, 
    sample: dict[str, Any], 
    B: int,
    sample_response: dict[str, Any],
    consistency_threshold: int = 10,
    max_answer_tokens: int = 10,
    cp_cache: bool = True,
) -> dict[str, Any]:
    messages = [{'role': 'user', 'content': sample['question'] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer.encode(prompt_text)
    trial_answer_ids = tokenizer.encode('\n</think>\n\\boxed{', add_special_tokens=False)

    past_key_values = DynamicCache() if cp_cache else None
    cum_reasoning_str = ''
    cum_reasoning_ids = []
    first_time = True
    prob_checks = []
    consecutive_count = 0
    last_answer = None

    sents = nltk.sent_tokenize(sample_response['method_output']['response'].split('</think>')[0])
    print(f"{len(sents)=}", flush=True)
    for sent_idx, sent in enumerate(sents):
        if sent_idx % 50 == 0: print(f"{sent_idx=}", flush=True)
        cum_reasoning_str += ('' if first_time else ' ') + sent
        
        # Extend KV cache to include sentence
        input_ids = tokenizer.encode(sent, add_special_tokens=False)
        if first_time:
            input_ids = tokenizer.encode(prompt_text) + input_ids
            first_time = False
        cum_reasoning_ids.extend(input_ids)
        if cp_cache:
            with torch.no_grad():
                # Move cache to GPU for forward pass
                outputs = model(
                    input_ids=torch.tensor(input_ids).unsqueeze(0).to(model.device),
                    past_key_values=past_key_values, num_logits_to_keep=1
                )
                # Move updated cache back to CPU to save GPU memory
                past_key_values = outputs['past_key_values']
            del outputs
            # torch.cuda.empty_cache()

        # Obtain trial answer
        trial_answer_inquiry_ids = cum_reasoning_ids + trial_answer_ids
        input_tensor = torch.tensor(trial_answer_inquiry_ids).unsqueeze(0).to(model.device)
        outputs = model.generate(
            input_ids=input_tensor,
            attention_mask=torch.ones_like(input_tensor),
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_answer_tokens,
            return_dict_in_generate=True,
            past_key_values=clone_cache(past_key_values) if cp_cache else None,
        )
        extra_work = len(outputs.sequences[0]) - len(trial_answer_inquiry_ids)
        answer_tokens = outputs.sequences[0][len(trial_answer_inquiry_ids):].cpu().tolist()
        answer_str = '\\boxed{' + tokenizer.decode(answer_tokens, skip_special_tokens=True)
        answer = parse(answer_str)
        prob_checks.append({
            'answer_tokens': answer_tokens,
            'answer_str': answer_str,
            'answer': str(answer[0]) if answer else '',
            'extra_work': extra_work,
        })

        if answer and verify(answer, last_answer):
            consecutive_count += 1
        else:
            consecutive_count = 1
            last_answer = answer
        if consecutive_count >= consistency_threshold:
            response = cum_reasoning_str + '\n</think>\n' + answer_str
            response_tokens = len(tokenizer.encode(response)) - len(prompt_ids)
            work = response_tokens + sum(pc['extra_work'] for pc in prob_checks)
            return {
                'response': response,
                'response_tokens': response_tokens,
                'work': work,
                'prob_checks': prob_checks,
                'stopped_early': True,
                'consistency_threshold': consistency_threshold,
                'max_answer_tokens': max_answer_tokens,
            }
    
    resp_tokens = len(tokenizer.encode(sample_response['method_output']['response']))
    return {
        'response': sample_response['method_output']['response'],
        'response_tokens': resp_tokens,
        'work': resp_tokens - len(prompt_ids) + sum(pc['extra_work'] for pc in prob_checks), # TODO: remove "-len(prompt_ids)"
        'prob_checks': prob_checks,
        'stopped_early': False,
        'consistency_threshold': consistency_threshold,
        'max_answer_tokens': max_answer_tokens,
    }
