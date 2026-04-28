import torch
from typing import Any
import transformers
from models import generate


def method_step_by_step(model, tokenizer, sample: dict[str, Any], B: int) -> dict[str, Any]:
    """Prompt the model to think step-by-step."""
    content = sample['question'] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    messages = [{"role": "user", "content": content}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    response = generate(
        model=model, tokenizer=tokenizer, messages=messages,
        B=B, do_sample=True
    )
    response_tokens = len(tokenizer.encode(response))
    return {"response": response, "messages": messages, 'response_tokens': response_tokens, 'work': response_tokens}



def method_budget_prompt(model, tokenizer, sample: dict[str, Any], B: int) -> dict[str, Any]:
    """Prompt the model with a token budget constraint."""
    content = (
        sample['question'] +
        f"\n\nIMPORTANT: You may think for up to {B} tokens. Ensure your response remains within the token limit. " +
        "Put your final answer in \\boxed{}."
    )
    messages = [{"role": "user", "content": content}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    response = generate(
        model=model, tokenizer=tokenizer, messages=messages,
        B=B, do_sample=True
    )
    response_tokens = len(tokenizer.encode(response))
    print(f"encoded response length: {response_tokens=}", flush=True)
    return {
        "prompt": content,
        "response": response,
        "messages": messages,
        'response_tokens': response_tokens,
        'work': response_tokens
    }


def method_chain_of_draft(model, tokenizer, sample: dict[str, Any], B: int) -> dict[str, Any]:
    content = (
        "Please reason step by step, but only keep minimum draft for each thinking step, with 10 words at most. Put your final answer within \\boxed{}.\n\n" +
        f"Example 1:\nQuestion: There are 15 trees in the grove. Grove workers will plant trees in the grove today. " + 
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\nAnswer: 21 - 15 = 6. \\boxed{6}\n\n" +
        f"Example 2:\nQuestion:If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n" + 
        "Answer: 3 + 2 = 5. \\boxed{5}\n\n" +
        f"Now here is your question:\n" + sample['question']
    )
    messages = [{"role": "user", "content": content}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    response = generate(
        model=model, tokenizer=tokenizer, messages=messages,
        B=B, do_sample=True
    )
    response_tokens = len(tokenizer.encode(response))
    return {
        "prompt": content,
        "response": response,
        "messages": messages,
        'response_tokens': response_tokens,
        'work': response_tokens
    }


def method_nothinking(model, tokenizer, sample: dict[str, Any], B: int) -> dict[str, Any]:
    """Prompt the model with a pre-filled thinking block that immediately ends."""
    content = sample['question'] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    messages = [{"role": "user", "content": content}]
    if 'nemotron' in model.name_or_path.lower():
        messages = [{"role": "system", "content": f"detailed thinking on"}] + messages
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if isinstance(model, transformers.models.qwen3.modeling_qwen3.Qwen3ForCausalLM):
        prompt += "<think>\nOkay, I think I have finished thinking.\n</think>\n"
    else:
        prompt += "Okay, I think I have finished thinking.</think>"
    
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    gen_kwargs = {
        "max_new_tokens": B,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": True,
        "bad_words_ids": [
            tokenizer.encode("<think>", add_special_tokens=False),
            tokenizer.encode(" <think>", add_special_tokens=False)
        ],
    }
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    response_tokens = len(tokenizer.encode(response))
    
    return {
        "response": response,
        "messages": messages,
        "response_tokens": response_tokens,
        "work": response_tokens,
    }

