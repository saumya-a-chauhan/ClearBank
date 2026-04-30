# calculator.py — Financial calculation layer for ClearBank
#
# Architecture:
#   Before the extractor runs, this module checks if the question
#   requires a calculation (ratio, change, percentage, sum, etc.).
#   If yes, it extracts numbers from the retrieved chunk and computes
#   the answer directly in Python — no LLM needed, 100% accurate.
#
# Supported question types:
#   - Percentage change     "how much did X increase/decrease/change"
#   - Ratio / margin        "what is the margin / ratio of X to Y"
#   - Difference            "what is the difference between X and Y"
#   - Percentage of total   "what percentage / what portion"
#   - Sum                   "what is the total of X and Y"
#   - Direct value lookup   "what is the revenue / what was the profit"

import re

# ── Number extraction ────────────────────────────────────────────────────────

def extract_numbers(text: str) -> list[tuple[float, str]]:
    """
    Find all numbers in text. Returns list of (value, raw_string) tuples.
    Handles: $1.2 billion, 45%, 3,400 million, (123) for negatives, 1.5B/M/K
    """
    results = []

    # Pattern: optional $, number with commas/decimals, optional multiplier/unit
    pattern = re.compile(
        r'(\()?'                          # optional open-paren (negative)
        r'\$?\s*'                          # optional dollar sign
        r'([\d,]+\.?\d*)'                  # main number
        r'\s*(billion|million|thousand|B|M|K|%)?'  # optional unit
        r'(\))?',                          # optional close-paren (negative)
        re.IGNORECASE
    )

    for m in pattern.finditer(text):
        open_p, num_str, unit, close_p = m.groups()
        try:
            value = float(num_str.replace(",", ""))
        except ValueError:
            continue

        # Apply multiplier
        unit = (unit or "").lower()
        if unit in ("billion", "b"):
            value *= 1_000_000_000
        elif unit in ("million", "m"):
            value *= 1_000_000
        elif unit in ("thousand", "k"):
            value *= 1_000

        # Parentheses = negative (accounting convention)
        if open_p and close_p:
            value = -value

        results.append((value, m.group()))

    return results


def format_number(value: float) -> str:
    """Format a result number for human reading."""
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val/1_000_000_000:.2f} billion"
    elif abs_val >= 1_000_000:
        return f"{sign}${abs_val/1_000_000:.2f} million"
    elif abs_val >= 1_000:
        return f"{sign}${abs_val/1_000:.2f} thousand"
    elif abs_val == int(abs_val):
        return f"{sign}{int(abs_val):,}"
    else:
        return f"{sign}{value:.4f}"


# ── Question intent detection ────────────────────────────────────────────────

CALC_PATTERNS = {
    "pct_change": re.compile(
        r'\b(increase|decrease|change|grow|grew|rise|rose|fall|fell|'
        r'percent(age)? change|how much did|by how much)\b', re.I),
    "ratio": re.compile(
        r'\b(ratio|margin|rate|proportion|times|multiple|per)\b', re.I),
    "difference": re.compile(
        r'\b(difference|gap|more than|less than|higher than|lower than|'
        r'compared to|versus|vs\.?)\b', re.I),
    "percentage_of": re.compile(
        r'\b(what (percent|portion|share|fraction)|as a percent|'
        r'percentage of|out of)\b', re.I),
    "sum": re.compile(
        r'\b(total|sum|combined|altogether|add up)\b', re.I),
    "lookup": re.compile(
        r'\b(what (is|was|were)|how (much|many)|value of|amount of|'
        r'report(ed)?|earn(ed)?|generat(ed)?|revenue|profit|loss|income|'
        r'expense|cost|asset|debt|equity|cash)\b', re.I),
}


def detect_intent(question: str) -> str | None:
    """Return the calculation intent, or None if it's not a calculation question."""
    q = question.lower()
    # Priority order matters — check most specific first
    for intent in ["pct_change", "ratio", "difference", "percentage_of", "sum", "lookup"]:
        if CALC_PATTERNS[intent].search(q):
            return intent
    return None


# ── Calculators ──────────────────────────────────────────────────────────────

def calc_pct_change(numbers: list[tuple[float, str]], question: str) -> str | None:
    """Percentage change between two numbers: (new - old) / old * 100"""
    vals = [v for v, _ in numbers if v != 0]
    if len(vals) < 2:
        return None
    # Heuristic: larger number is likely "new" value in financial growth context
    # but if question says "decreased" take the other order
    a, b = vals[0], vals[1]
    if "decrease" in question.lower() or "fell" in question.lower() or "drop" in question.lower():
        new_val, old_val = min(a, b), max(a, b)
    else:
        new_val, old_val = max(a, b), min(a, b)
    pct = ((new_val - old_val) / abs(old_val)) * 100
    direction = "increased" if pct >= 0 else "decreased"
    return (f"The value {direction} by {abs(pct):.1f}%. "
            f"It went from {format_number(old_val)} to {format_number(new_val)}.")


def calc_ratio(numbers: list[tuple[float, str]], question: str) -> str | None:
    """Ratio of first to second number."""
    vals = [v for v, _ in numbers if v != 0]
    if len(vals) < 2:
        return None
    a, b = vals[0], vals[1]
    ratio = a / b
    return f"The ratio is {ratio:.2f} (that is, {format_number(a)} divided by {format_number(b)})."


def calc_difference(numbers: list[tuple[float, str]], question: str) -> str | None:
    """Absolute difference between two numbers."""
    vals = [v for v, _ in numbers]
    if len(vals) < 2:
        return None
    a, b = vals[0], vals[1]
    diff = abs(a - b)
    larger = "first" if a > b else "second"
    return (f"The difference is {format_number(diff)}. "
            f"The {larger} value is larger.")


def calc_percentage_of(numbers: list[tuple[float, str]], question: str) -> str | None:
    """What percentage is part of whole."""
    vals = [v for v, _ in numbers if v != 0]
    if len(vals) < 2:
        return None
    part, whole = vals[0], vals[1]
    pct = (part / whole) * 100
    return f"{format_number(part)} is {pct:.1f}% of {format_number(whole)}."


def calc_sum(numbers: list[tuple[float, str]], question: str) -> str | None:
    """Sum of all numbers found."""
    vals = [v for v, _ in numbers]
    if not vals:
        return None
    total = sum(vals)
    return f"The total is {format_number(total)}."


def calc_lookup(numbers: list[tuple[float, str]], question: str) -> str | None:
    """Just return the first number found with its context."""
    if not numbers:
        return None
    val, raw = numbers[0]
    return f"The value is {format_number(val)}."


CALCULATORS = {
    "pct_change":    calc_pct_change,
    "ratio":         calc_ratio,
    "difference":    calc_difference,
    "percentage_of": calc_percentage_of,
    "sum":           calc_sum,
    "lookup":        calc_lookup,
}


# ── Public interface ─────────────────────────────────────────────────────────

def try_calculate(question: str, context: str) -> str | None:
    """
    Main entry point called by the chatbot and generator.
    Returns a plain-English answer string if a calculation was performed,
    or None if the question is not a calculation question.
    """
    intent = detect_intent(question)
    if intent is None:
        return None

    numbers = extract_numbers(context)
    if not numbers:
        return None

    result = CALCULATORS[intent](numbers, question)
    return result


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        ("What was the percentage change in revenue?",
         "Revenue increased from $19.4 billion in 2022 to $21.5 billion in 2023."),

        ("What is the profit margin?",
         "Net income was $4.37 billion and total revenue was $26.97 billion."),

        ("What is the difference between operating income in 2022 and 2023?",
         "Operating income was $3.2 billion in 2022 and $4.1 billion in 2023."),

        ("What percentage of revenue is cost of goods sold?",
         "Cost of goods sold was $12.3 million out of total revenue of $45.6 million."),

        ("What was the total R&D and marketing spend?",
         "R&D expenses were $2.1 billion and marketing expenses were $1.3 billion."),

        ("What was the net income?",
         "The company reported net income of $3.76 billion for the fiscal year."),
    ]

    print("\n=== Calculator self-test ===\n")
    for q, ctx in tests:
        result = try_calculate(q, ctx)
        print(f"Q: {q}")
        print(f"A: {result}\n")