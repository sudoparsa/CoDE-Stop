import re
import time
from typing import Any

EQUALITY_TEMPLATE = """
Look at the following two expressions (answers to a math problem) and judge whether they are equivalent. Only perform trivial simplifications

Examples:

    Expression 1: $2x+3$
    Expression 2: $3+2x$

Yes

    Expression 1: 3/2
    Expression 2: 1.5

Yes

    Expression 1: $x^2+2x+1$
    Expression 2: $y^2+2y+1$

No

    Expression 1: $x^2+2x+1$
    Expression 2: $(x+1)^2$

Yes

    Expression 1: 3245/5
    Expression 2: 649

No
(these are actually equal, don't mark them equivalent if you need to do nontrivial simplifications)

    Expression 1: 2/(-3)
    Expression 2: -2/3

Yes
(trivial simplifications are allowed)

    Expression 1: 72 degrees
    Expression 2: 72

Yes
(give benefit of the doubt to units)

    Expression 1: 64
    Expression 2: 64 square feet

Yes
(give benefit of the doubt to units)

---

YOUR TASK


Respond with only "Yes" or "No" (without quotes). Do not include a rationale.

    Expression 1: %(expression1)s
    Expression 2: %(expression2)s
""".strip()


def extract_post_thinking(response: str) -> str:
    """Extract post-thinking content (after </think> tag).

    If no </think> tag is found, returns the last non-empty paragraph of the
    response (split on double newlines), since reasoning models that omit the
    tag still typically place the final answer in the last paragraph.
    """
    match = re.search(r'</think>', response, re.IGNORECASE)
    if match:
        return response[match.end():].strip()
    paragraphs = [p.strip() for p in response.split('\n\n')]
    non_empty = [p for p in paragraphs if p]
    return non_empty[-1] if non_empty else response


def extract_boxed_answer(text: str) -> str:
    """
    Extract the content of the last \\boxed{} in text, handling nested braces.
    Returns the full text if no \\boxed{} is found.
    """
    matches = list(re.finditer(r'\\boxed\{', text))
    if not matches:
        return text
    # Use the last match — the final answer in a chain-of-thought response
    start = matches[-1].end()  # position right after the opening {
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
        i += 1
    if depth == 0:
        return text[start:i - 1]
    return text  # malformed \boxed{}, return full text as fallback


def build_eval_messages(answer: str, ground_truth: str, template: str) -> list[dict]:
    """Build the chat message list for an LLM evaluation request using the given template."""
    user_content = template % {"expression1": answer, "expression2": ground_truth}
    return [
        {"role": "user", "content": user_content},
    ]


def validate_answer_llm(
    response: str,
    ground_truth: str,
    client,
    model: str,
    template: str = EQUALITY_TEMPLATE,
) -> dict[str, Any]:
    """
    Validate the model's answer against the ground truth using an LLM as judge.

    Extracts the post-thinking part of the response and asks the LLM whether the
    answer is correct. Retries with exponential backoff on rate-limit errors (429).

    Returns a dict compatible with validate_answer_math_verify, with additional
    fields: llm_eval=True, llm_model, llm_response.
    """
    post_thinking = extract_post_thinking(response)
    answer = extract_boxed_answer(post_thinking)
    messages = build_eval_messages(answer, ground_truth, template)

    max_retries = 6
    delay = 5.0
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=5,
                temperature=0.0,
            )
            content = resp.choices[0].message.content.strip().lower()
            is_correct = content.startswith("yes")
            return {
                "post_thinking": post_thinking,
                "answer": answer,
                "is_correct": is_correct,
                "llm_eval": True,
                "llm_model": model,
                "llm_response": content,
            }
        except Exception as e:
            last_exc = e
            err_str = str(e).lower()
            is_rate_limit = "429" in str(e) or "rate_limit" in err_str or "rate limit" in err_str
            if not is_rate_limit:
                raise
            if attempt < max_retries - 1:
                print(f"Rate limit hit, retrying in {delay:.0f}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            # On last attempt fall through to raise RuntimeError below

    raise RuntimeError(f"LLM eval failed after {max_retries} retries due to rate limits") from last_exc


def extract_multiple_choice_answer(text: str) -> str | None:
    """Extract a multiple-choice letter (A/B/C/D) from text.

    Tries several common patterns in priority order:
    1. \\boxed{A} style
    2. **A** (bold) style
    3. "answer is (A)" / "answer: A" / "answer is A" style
    4. "The answer is A" at end of sentence
    5. Last standalone bare letter A/B/C/D in the text

    Returns the uppercase letter, or None if not found.
    """
    patterns = [
        r'\\boxed\{([A-Da-d])\}',                          # \boxed{A}
        r'\*\*([A-Da-d])\*\*',                              # **A**
        r'(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-Da-d])\)?', # answer is (A) / answer: A
        r'\(([A-Da-d])\)\s*$',                              # ends with (A)
        r'\b([A-Da-d])\b',                                  # bare letter (last match used)
    ]
    for pattern in patterns[:-1]:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    # For the bare-letter fallback, use the last occurrence
    matches = re.findall(patterns[-1], text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    return None


def validate_answer_multiple_choice(response: str, ground_truth: str) -> dict:
    """Validate a multiple-choice response against the ground-truth letter (A/B/C/D).

    Extracts the post-thinking portion of the response and searches for the
    model's chosen answer letter using `extract_multiple_choice_answer`.

    Returns a dict with:
        post_thinking   - text after </think> (or last paragraph)
        extracted_letter - letter found in response, or None
        is_correct       - whether extracted_letter matches ground_truth
    """
    post_thinking = extract_post_thinking(response)
    extracted_letter = extract_multiple_choice_answer(post_thinking)
    is_correct = extracted_letter is not None and extracted_letter == ground_truth.upper()
    return {
        "post_thinking": post_thinking,
        "extracted_letter": extracted_letter,
        "is_correct": is_correct,
    }

def _run_test_worker(ground_truth: str, code: str) -> tuple[Any, Any, bool]:
    import sys
    import os
    lcb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "LiveCodeBench")
    if lcb_path not in sys.path:
        sys.path.append(lcb_path)

    from lcb_runner.evaluation.testing_util import run_test

    sample_dict = {"input_output": ground_truth}
    try:
        results, metadata = run_test(sample=sample_dict, test=code, timeout=6)
        # Results is a list of statuses (True or error code) for each test case
        is_correct = isinstance(results, list) and len(results) > 0 and all(r is True for r in results)
        return results, metadata, is_correct
    except Exception as e:
        return [-4], {"error": str(e)}, False


def validate_answer_lcb(response: str, ground_truth: str) -> dict[str, Any]:
    """Validate a Python code response against LiveCodeBench test cases.

    Extracts the python code block from the response and executes it using LCB testing_util.
    """
    import multiprocessing

    post_thinking = extract_post_thinking(response)
    
    # Extract code from ```python ... ``` block
    code = ""
    match = re.search(r'```python\n(.*?)\n```', post_thinking, re.DOTALL)
    if match:
        code = match.group(1)
    else:
        # Fallback to general code block or raw text if not found
        match = re.search(r'```(.*?)```', post_thinking, re.DOTALL)
        code = match.group(1).strip() if match else post_thinking.strip()

    # Isolate reliability_guard modifications inside a spawned process
    try:
        with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            results, metadata, is_correct = pool.apply(_run_test_worker, (ground_truth, code))
    except Exception as e:
        results = [-4]
        metadata = {"error": f"Pool Error: {str(e)}"}
        is_correct = False

    return {
        "post_thinking": post_thinking,
        "extracted_code": code,
        "results": results,
        "metadata": metadata,
        "is_correct": is_correct,
    }
