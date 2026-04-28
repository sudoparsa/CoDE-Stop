import torch
from transformers import LogitsProcessor
from typing import Any


class AnswerConvergenceLogitsProcessor(LogitsProcessor):
    """
    A logits processor that:
    1. Boosts the </think> token probability to encourage ending thinking
    2. Forces \\boxed{ after </think>\n
    3. Forces EOS after the boxed answer is complete
    """
    
    def __init__(self, tokenizer, bias_factor: float = 0.6):
        self.tokenizer = tokenizer
        self.bias_factor = bias_factor
        
        # Pre-compute token IDs
        self.think_end_id = tokenizer("</think>", add_special_tokens=False)['input_ids'][0]
        self.think_newline_ids = tokenizer("</think>\n", add_special_tokens=False)['input_ids']
        self.think_and_start_answer_ids = tokenizer("</think>\n\\", add_special_tokens=False)['input_ids']
        self.boxed_start_id = tokenizer("\\boxed{", add_special_tokens=False)['input_ids'][0]
        self.boxed_word_id = tokenizer("boxed", add_special_tokens=False)['input_ids'][0]
        self.newline_id = tokenizer("\n", add_special_tokens=False)['input_ids'][0]
        self.newline_double_id = tokenizer("\n\n", add_special_tokens=False)['input_ids'][0]
        self.eos_token_id = tokenizer.eos_token_id
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Process logits for a single sequence."""
        # Work with the sequence (assuming batch size 1)
        token_ids = input_ids[0].tolist()
        
        if len(token_ids) > 0:
            # If last token is </think>, force newline
            if token_ids[-1] == self.think_end_id:
                scores[:, self.newline_id] = 1e6
            
            # If last tokens are </think>\n, force \boxed{
            if token_ids[-len(self.think_newline_ids):] == self.think_newline_ids:
                scores[:, self.boxed_start_id] = 1e6
            
            # If last tokens are </think>\n\, force "boxed"
            if token_ids[-len(self.think_and_start_answer_ids):] == self.think_and_start_answer_ids:
                scores[:, self.boxed_word_id] = 1e6

            # Boost </think> token if we haven't ended thinking yet
            if self.think_end_id not in token_ids:
                bias = self.bias_factor * (scores.max() - scores.mean())
                scores[:, self.think_end_id] += bias
        
        # Force EOS after boxed answer (after </think>\n\boxed{...} followed by newline)
        has_think_and_answer = False
        if len(token_ids) >= len(self.think_and_start_answer_ids):
            has_think_and_answer = any(
                token_ids[i:i+len(self.think_and_start_answer_ids)] == self.think_and_start_answer_ids
                for i in range(len(token_ids) - len(self.think_and_start_answer_ids) + 1)
            )
        if has_think_and_answer and token_ids[-1] in (self.newline_id, self.newline_double_id):
            scores[:, self.eos_token_id] = 1e6
        
        return scores


def method_ansconv_boost(
    model, 
    tokenizer, 
    sample: dict[str, Any], 
    B: int,
    bias_factor: float = 0.01,
) -> dict[str, Any]:
    """
    Uses a custom logits processor to:
    - Boost </think> token probability during generation
    - Force proper answer formatting after </think>
    """
    content = (
        "Solve the following math problem. "
        "Directly output your final answer within \\boxed{}. DO NOT say anything else.\n\n"
        f"Question: {sample['question']}"
    )
    messages = [{"role": "user", "content": content}]
    
    # Prepare input
    device = next(model.parameters()).device
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Generate with custom logits processor
    logits_processor = AnswerConvergenceLogitsProcessor(tokenizer, bias_factor=bias_factor)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=B,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            logits_processor=[logits_processor],
        )
    
    input_length = inputs["input_ids"].shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    
    return {
        "response": response,
        "messages": messages,
        "bias_factor": bias_factor,
    }
