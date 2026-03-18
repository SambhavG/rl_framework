"""Reward functions for verl tasks (Countdown, multiplication, Wordle).

verl's BatchRewardManager calls compute_score with keyword arguments:
  data_sources: list[str]
  solution_strs: list[str]
  ground_truths: list[str]
  extra_infos: list[Any]
and expects a list[float] of scores back.

The data_source field routes to the correct scorer:
  - "countdown"      → arithmetic expression evaluation vs. target
  - "multiplication" → \\boxed{} integer extraction
  - "wordle"         → simulated Wordle game evaluation
"""

import re


# ---------------------------------------------------------------------------
# Countdown scorer (mirrors CountdownEnv.score in piperl/environment.py)
# ---------------------------------------------------------------------------


def _score_countdown(solution_str: str, ground_truth: str) -> float:
    r"""Score a Countdown response by evaluating the \boxed{} expression.

    Reward:
      1.0  — expression evaluates exactly to the target (within 0.001)
      0.5  — expression is within 10 of the target
      0.0  — otherwise or parse/eval error
    """
    try:
        target = int(ground_truth.strip())
    except (ValueError, TypeError):
        return 0.0

    matches = re.findall(r"\\boxed\{([^}]*)\}", solution_str)
    if not matches:
        return 0.0

    expr = matches[-1].strip()
    try:
        if not re.match(r"^[\d\s\+\-\*/\(\)\.]+$", expr):
            return 0.0
        if "**" in expr:
            return 0.0
        result = eval(expr)  # Safe: validated to only contain arithmetic
        if abs(result - target) < 0.001:
            return 1.0
        elif abs(result - target) <= 10:
            return 0.5
        else:
            return 0.0
    except Exception:
        return 0.0


def _score_one(solution_str, ground_truth):
    r"""Score a single multiplication response by extracting \boxed{...} answer."""
    matches = re.findall(r"\\boxed\{([^}]*)\}", solution_str)
    if not matches:
        return 0.0
    raw = matches[-1]
    try:
        cleaned = raw.strip().replace(",", "").replace(" ", "")
        try:
            parsed = int(cleaned)
        except ValueError:
            parsed = int(float(cleaned))
        return 1.0 if str(parsed) == str(ground_truth) else 0.0
    except (ValueError, TypeError, OverflowError):
        return 0.0


# ---------------------------------------------------------------------------
# Wordle scorer
# ---------------------------------------------------------------------------


def _wordle_feedback(guess: str, target: str) -> str:
    """Return Wordle emoji feedback for a guess against target."""
    if len(guess) != 5 or len(target) != 5:
        return "\u2b1c" * 5
    feedback = [""] * 5
    target_chars = list(target)
    # First pass: correct position (green)
    for i in range(5):
        if guess[i] == target[i]:
            feedback[i] = "\U0001f7e9"  # green
            target_chars[i] = None
    # Second pass: wrong position (yellow) or absent (gray)
    for i in range(5):
        if feedback[i]:
            continue
        if guess[i] in target_chars:
            feedback[i] = "\U0001f7e8"  # yellow
            target_chars[target_chars.index(guess[i])] = None
        else:
            feedback[i] = "\u2b1c"  # gray
    return "".join(feedback)


def _score_wordle(solution_str: str, ground_truth: str) -> float:
    """Score a Wordle response by simulating the game.

    The model is expected to output guesses in the format:
      guess: WORD
    We simulate the Wordle game and score based on whether the model
    guesses correctly within 6 attempts.

    Scoring:
      - Correct guess: 1.0 - 0.1 * (num_guesses - 1)  (max 1.0 for first guess)
      - No correct guess in 6 tries: 0.0
    """
    target = ground_truth.strip().upper()
    # Extract guesses from the response
    guesses = re.findall(
        r"^\s*guess[:\s]+([A-Za-z]{5})\s*$", solution_str, re.IGNORECASE | re.MULTILINE
    )
    if not guesses:
        # No structured guesses found — return 0 rather than matching
        # arbitrary 5-letter words in reasoning text (which would produce
        # spurious rewards when common words like "think" match a target).
        return 0.0

    for i, guess in enumerate(guesses[:6]):
        if guess.upper() == target:
            return max(0.0, 1.0 - 0.1 * i)
    return 0.0


def compute_score(
    data_sources, solution_strs, ground_truths, extra_infos=None, **kwargs
):
    """Batch scoring interface expected by verl's BatchRewardManager.

    Routes to the correct scorer based on data_source:
      - "countdown"      → arithmetic expression evaluation vs. target
      - "multiplication" → boxed answer extraction
      - "wordle"         → simulated Wordle game

    Args:
        data_sources: List of dataset identifiers.
        solution_strs: List of model response texts.
        ground_truths: List of correct answers as strings.
        extra_infos: Optional list of extra metadata (unused).
        **kwargs: Any additional keyword arguments from verl.

    Returns:
        List of float scores.
    """
    scores = []
    for ds, sol, gt in zip(data_sources, solution_strs, ground_truths):
        if ds == "countdown":
            scores.append(_score_countdown(sol, gt))
        elif ds == "wordle":
            scores.append(_score_wordle(sol, gt))
        else:
            scores.append(_score_one(sol, gt))
    return scores
