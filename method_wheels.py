import torch
from typing import Any, Tuple
from transformers.cache_utils import DynamicCache
import nltk

from env_vars import NLTK_CACHE_DIR

if NLTK_CACHE_DIR is not None:
    if NLTK_CACHE_DIR not in nltk.data.path:
        nltk.data.path.append(NLTK_CACHE_DIR)
        print(f"ADDED NLTK CACHE DIR: {NLTK_CACHE_DIR}")
else:
    print("NO NLTK CACHE DIR SET")

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', download_dir=NLTK_CACHE_DIR)


def get_token_rank(model, input_ids: torch.Tensor, past_key_values: DynamicCache, target_token_id: int) -> Tuple[int, DynamicCache]:
    """Get the rank of target_token_id in the next token prediction. Returns updated cache (stays on GPU)."""
    with torch.no_grad():
        outputs = model(input_ids, past_key_values=past_key_values, num_logits_to_keep=1)
        logits = outputs.logits[0, -1]
        target_logit = logits[target_token_id]
        rank = (logits > target_logit).sum().item() + 1
    return rank, outputs.past_key_values


def check_early_stop(ranks: list[int]) -> bool:
    """Check if any of the 4 early stopping conditions are met."""
    if not ranks:
        return False
    curr = ranks[-1]
    
    # Condition 1: current rank <= 5
    if curr <= 5:
        return True
    
    # Condition 2: curr <= 10 and prev1 <= 50, prev2 <= 100, prev3 <= 1000
    if len(ranks) >= 4 and curr <= 10:
        if ranks[-2] <= 50 and ranks[-3] <= 100 and ranks[-4] <= 1000:
            return True
    
    # Condition 3: current and prev 2 all <= 20
    if len(ranks) >= 3:
        if all(r <= 20 for r in ranks[-3:]):
            return True
    
    # Condition 4: current and prev 5 all <= 50
    if len(ranks) >= 6:
        if all(r <= 50 for r in ranks[-6:]):
            return True
    
    return False


def method_wheels(model, tokenizer, sample: dict[str, Any], B: int, sample_response: dict[str, Any], cp_cache: bool = True) -> dict[str, Any]:
    content = sample['question'] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

    prompt_text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': content}],
        add_generation_prompt=True,
        tokenize=False
    )
    stop_think_token_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    
    response_text = sample_response['method_output']['response']
    if '</think>' in response_text:
        thinking_part = response_text.split('</think>')[0]
    else:
        thinking_part = response_text
    
    sentences = nltk.sent_tokenize(thinking_part)
    
    cum_reasoning_str = ''
    cum_input_ids = tokenizer.encode(prompt_text)
    past_key_values = DynamicCache() if cp_cache else None
    ranks = []
    first_time = True
    num_reasoning_tokens = 0
    
    for sent in sentences:
        cum_reasoning_str += ('' if first_time else ' ') + sent
        sent_ids = tokenizer.encode(('' if first_time else ' ') + sent, add_special_tokens=False)
        if first_time:
            delta_input_ids = torch.tensor([cum_input_ids + sent_ids]).to(model.device)
            first_time = False
        else:
            delta_input_ids = torch.tensor([sent_ids]).to(model.device)
        cum_input_ids.extend(sent_ids)
        num_reasoning_tokens += len(sent_ids)
        
        if cp_cache:
            rank, past_key_values = get_token_rank(model, delta_input_ids, past_key_values, stop_think_token_id)
        else:
            rank, _ = get_token_rank(model, torch.tensor([cum_input_ids]).to(model.device), None, stop_think_token_id)
        ranks.append(rank)
        
        if check_early_stop(ranks):
            # Generate answer after early stop
            if sample.get('is_lcb'):
                stop_str = "\n</think>\n\n**Final Answer**\nThe final code is:\n```python\n"
                max_new_tokens = 300
            else:
                stop_str = "\n</think>\n\n**Final Answer**\nThe final answer is: \\boxed{"
                max_new_tokens = 50

            stop_ids = tokenizer.encode(stop_str, add_special_tokens=False)
            full_input_ids = torch.tensor([cum_input_ids + stop_ids]).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    full_input_ids,
                    attention_mask=torch.ones_like(full_input_ids),
                    pad_token_id=tokenizer.eos_token_id,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    past_key_values=past_key_values if cp_cache else None,  # Already on GPU if passed
                )
            generated_ids = outputs[0][len(cum_input_ids) + len(stop_ids):]
            response = cum_reasoning_str + tokenizer.decode(stop_ids + generated_ids.tolist(), skip_special_tokens=True)
            response_tokens = num_reasoning_tokens + len(stop_ids) + len(generated_ids)
            
            return {
                'response': response,
                'response_tokens': response_tokens,
                'work': response_tokens + len(ranks),
                'ranks': ranks,
                'stopped_early': True,
                'stop_sentence_idx': len(ranks) - 1,
            }
    
    resp_tokens = len(tokenizer.encode(response_text))
    return {
        'response': response_text,
        'response_tokens': resp_tokens,
        'work': resp_tokens + len(ranks),
        'ranks': ranks,
        'stopped_early': False,
    }
