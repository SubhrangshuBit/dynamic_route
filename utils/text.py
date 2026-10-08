# coding=utf-8
"""Answer extraction utilities for radiology QA question types."""

import re

# Question-type family lookup (kept here to avoid circular imports)
_QTYPE_ID_TO_FAMILY = {
    0: "letter_choice",
    1: "open_ended",
    2: "yes_no",
    3: "letter_choice",
    4: "classification",
    5: "true_false",
    6: "open_ended",
    7: "yes_no",
    8: "open_ended",
    9: "open_ended",
    10: "open_ended",
    11: "letter_choice",
    12: "letter_choice",
}
_QTYPE_NAME_TO_FAMILY = {
    "Multiple Choice QA": "letter_choice",
    "Minimal Pair Discrimination": "letter_choice",
    "Choice Verification": "letter_choice",
    "True/False": "true_false",
    "Opposite Statement (Contradiction)": "yes_no",
    "Yes/No QA": "yes_no",
    "Classification": "classification",
    "Factual QA": "open_ended",
    "Extraction": "open_ended",
    "Fill-in-the-Blank": "open_ended",
    "Cloze (Masked Word)": "open_ended",
    "Sentence Completion": "open_ended",
}


def _answer_family(question_type_id=None, question_type=None):
    """Resolve the evaluation family for a question type ID or name."""
    if question_type_id is not None:
        return _QTYPE_ID_TO_FAMILY.get(int(question_type_id), "letter_choice")
    if question_type is not None:
        return _QTYPE_NAME_TO_FAMILY.get(str(question_type), "letter_choice")
    return "letter_choice"


# Type-specific answer extractors
def extract_true_false(completion):
    """Extract True / False from a free-form model response."""
    if not completion:
        return None
    low = completion.strip().lower()

    if re.match(r"^true\b", low):
        return "True"
    if re.match(r"^false\b", low):
        return "False"

    m = re.search(r"\b(?:answer|statement|finding)\s+is\s+(true|false)\b", low)
    if m:
        return "True" if m.group(1) == "true" else "False"

    has_true = bool(re.search(r"\btrue\b", low))
    has_false = bool(re.search(r"\bfalse\b", low))
    if has_true and not has_false:
        return "True"
    if has_false and not has_true:
        return "False"
    return None


def extract_yes_no(completion):
    """Extract Yes / No from a free-form model response."""
    if not completion:
        return None
    low = completion.strip().lower()

    if re.match(r"^yes\b", low):
        return "Yes"
    if re.match(r"^no\b", low):
        return "No"

    m = re.search(r"\b(?:answer|response)\s+is\s+(yes|no)\b", low)
    if m:
        return "Yes" if m.group(1) == "yes" else "No"

    has_yes = bool(re.search(r"\byes\b", low))
    has_no = bool(re.search(r"\bno\b", low))
    if has_yes and not has_no:
        return "Yes"
    if has_no and not has_yes:
        return "No"
    return None


def extract_classification(completion):
    """Extract classification label from a free-form model response."""
    if not completion:
        return None
    text = completion.strip()
    text = re.sub(
        r"^(the\s+)?(answer|classification|category|label)\s*(is|:)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip().rstrip(".")
    return text if text else None


def extract_answer_by_type(
    completion, question_type_id=None, question_type=None
):
    """
    Dispatch answer extraction to the appropriate method based on question type.

    Falls back to the existing MCQ letter extractor when type info is absent.
    """
    family = _answer_family(question_type_id, question_type)

    if family == "letter_choice":
        if question_type_id == 3:
            option_range = "a-dA-D"
        elif question_type_id in (11, 12):
            option_range = "a-bA-B"
        else:
            option_range = "a-cA-C"
        return extract_answer(completion, option_range=option_range)

    if family == "true_false":
        return extract_true_false(completion)

    if family == "yes_no":
        return extract_yes_no(completion)

    if family == "classification":
        return extract_classification(completion)

    # open_ended — return cleaned text
    return completion.strip() if completion else None


def extract_answer(completion, option_range="a-eA-E"):
    """
    Extract answer ("A", "B", "C", "D", etc.) from the response.
    :param completion: model's response
    :param option_range: range of options to look for (default is 'a-eA-E')
    :return: the best option to the multi-option problem
    """
    # The range of letters to look for (default is '\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097F')
    potential_letters = (
        "\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097f"
    )

    # Replace asterisks with newlines for better processing
    completion = completion.replace("*", "\n")

    # Determine the last letter in the option range
    last_letter = option_range[-1]

    # Adjust the option range for patterns excluding 'A'
    if last_letter.lower() == "b":
        opt_wo_a = "bA-B"
    else:
        opt_wo_a = "b-" + last_letter.lower() + "A-" + last_letter.upper()

    # Extend potential letters to include numbers
    letter_and_num = potential_letters + "0-9"

    # Define patterns to match the correct answer format
    patterns = [
        # Matches "A.", "B.", etc. at the beginning of a line
        re.compile(rf"^([{option_range}])\."),
        # Matches "correct answer is (A)" and similar formats
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect answer is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "best answer is (A)" and similar formats
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est answer is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "correct option is (A)" and similar formats
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect option is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "best option is (A)" and similar formats
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est option is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "correct choice is (A)" and similar formats
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]orrect choice is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "best choice is (A)" and similar formats
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"[bB]est choice is[^{potential_letters}]*([{option_range}])$"
        ),
        # Matches "answer is (A)" and similar formats
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[aA]nswer is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(rf"[aA]nswer is[^{potential_letters}]*([{option_range}])$"),
        # Matches "option is (A)" and similar formats
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[oO]ption is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(rf"[oO]ption is[^{potential_letters}]*([{option_range}])$"),
        # Matches "choice is (A)" and similar formats
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]hoice is[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(rf"[cC]hoice is[^{potential_letters}]*([{option_range}])$"),
        # Matches "is: (A)" and similar formats
        re.compile(
            rf"is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)"
        ),
        # Matches "would be (A)" and similar formats
        re.compile(
            rf"would be[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"would be[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf"would be[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf"would be[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf"would be[^{letter_and_num}]*([{opt_wo_a}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(rf"would be[^{potential_letters}]*\(([{option_range}])\)"),
        re.compile(rf"would be[^{potential_letters}]*\[([{option_range}])\]"),
        re.compile(
            rf"would be[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(rf"would be[^{potential_letters}]*([{option_range}])\)"),
        re.compile(rf"would be[^{potential_letters}]*([{option_range}])$"),
        # Matches "is (A)" and similar formats
        re.compile(
            rf"is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"is[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"is[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"is[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)"
        ),
        re.compile(
            rf"is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)"
        ),
        # Matches "be (A)" and similar formats
        re.compile(rf"is[^{letter_and_num}]+([{option_range}])\)"),
        re.compile(rf"be[^{letter_and_num}]+([{option_range}])\)"),
        re.compile(
            rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is"
        ),
        re.compile(
            rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would"
        ),
        re.compile(
            rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could"
        ),
        re.compile(
            rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will"
        ),
        # Matches "(A)" followed by any other characters
        re.compile(
            rf":+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(rf":+[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(rf":+[^{letter_and_num}]*([{option_range}])\)"),
        re.compile(rf"[^{letter_and_num}]+([{option_range}])\)$"),
        re.compile(
            rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]"
        ),
    ]

    # Check for matches with defined patterns
    for pattern in patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Count occurrences of left and right parentheses
    count_left_paren = completion.count("(")
    count_right_paren = completion.count(")")

    # Adjust patterns if right parentheses are more frequent
    if count_right_paren > count_left_paren:
        patterns = [
            # Matches "(A)" followed by any other characters, adjusted for more right parentheses
            re.compile(
                rf"^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*is"
            ),
            re.compile(
                rf"^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*would"
            ),
            re.compile(
                rf"^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*could"
            ),
            re.compile(
                rf"^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*will"
            ),
            re.compile(
                rf"^[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)"
            ),
            re.compile(rf"^[^{letter_and_num}]*([{option_range}])\)"),
            re.compile(
                rf":+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)"
            ),
            re.compile(
                rf"\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*is"
            ),
            re.compile(
                rf"\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*would"
            ),
            re.compile(
                rf"\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*could"
            ),
            re.compile(
                rf"\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*will"
            ),
            re.compile(
                rf"\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]"
            ),
            re.compile(rf"\n+[^{potential_letters}]*([{option_range}])\)$"),
            re.compile(rf"\n+[^{potential_letters}]*([{option_range}])\)"),
            re.compile(rf"is[^{letter_and_num}]+([{option_range}])\)"),
            re.compile(rf"be[^{letter_and_num}]+([{option_range}])\)"),
            re.compile(
                rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is"
            ),
            re.compile(
                rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would"
            ),
            re.compile(
                rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could"
            ),
            re.compile(
                rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will"
            ),
            re.compile(
                rf":+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]"
            ),
            re.compile(rf":+[^{letter_and_num}]*([{option_range}])\)$"),
            re.compile(rf":+[^{letter_and_num}]*([{option_range}])\)"),
            re.compile(rf"[^{letter_and_num}]+([{option_range}])\)$"),
            re.compile(
                rf"[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]"
            ),
        ]

        # Check for matches with the adjusted patterns
        for pattern in patterns:
            match = pattern.search(completion)
            if match:
                return match.group(1).upper()

    # Define additional patterns to match correct answers
    additional_patterns = [
        # Matches "A"
        re.compile(
            rf"^[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]*$"
        ),
        # Matches "(A) is", "[A] is", "{A} is", and similar formats
        re.compile(rf"\(([{option_range}])\)[^{potential_letters}]*is"),
        re.compile(rf"\[([{option_range}])\][^{potential_letters}]*is"),
        re.compile(rf"\{{([{option_range}])\}}[^{potential_letters}]*is"),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*is"
        ),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^"
            rf"{potential_letters}]*is"
        ),
        re.compile(rf"^([{option_range}])\)[^{potential_letters}]*is"),
        re.compile(
            rf"^([{option_range}])[^{letter_and_num}][^{potential_letters}]*is"
        ),
        # Matches "(A) would", "[A] would", "{A} would", and similar formats
        re.compile(rf"\(([{option_range}])\)[^{potential_letters}]*would"),
        re.compile(rf"\[([{option_range}])\][^{potential_letters}]*would"),
        re.compile(rf"\{{([{option_range}])\}}[^{potential_letters}]*would"),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*would"
        ),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^"
            rf"{potential_letters}]*would"
        ),
        re.compile(rf"^([{option_range}])\)[^{potential_letters}]*would"),
        re.compile(
            rf"^([{option_range}])[^{letter_and_num}][^{potential_letters}]*would"
        ),
        # Matches "(A) could", "[A] could", "{A} could", and similar formats
        re.compile(rf"\(([{option_range}])\)[^{potential_letters}]*could"),
        re.compile(rf"\[([{option_range}])\][^{potential_letters}]*could"),
        re.compile(rf"\{{([{option_range}])\}}[^{potential_letters}]*could"),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*could"
        ),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^"
            rf"{potential_letters}]*could"
        ),
        re.compile(rf"^([{option_range}])\)[^{potential_letters}]*could"),
        re.compile(
            rf"^([{option_range}])[^{letter_and_num}][^{potential_letters}]*could"
        ),
        # Matches "(A) will", "[A] will", "{A} will", and similar formats
        re.compile(rf"\(([{option_range}])\)[^{potential_letters}]*will"),
        re.compile(rf"\[([{option_range}])\][^{potential_letters}]*will"),
        re.compile(rf"\{{([{option_range}])\}}[^{potential_letters}]*will"),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*will"
        ),
        re.compile(
            rf"[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^"
            rf"{potential_letters}]*will"
        ),
        re.compile(rf"^([{option_range}])\)[^{potential_letters}]*will"),
        re.compile(
            rf"^([{option_range}])[^{letter_and_num}][^{potential_letters}]*will"
        ),
        # Matches "option: (A)" and similar formats
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[oO]ption:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]"
        ),
        re.compile(rf"[oO]ption:+[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(
            rf"[oO]ption:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(rf"[oO]ption:+[^{letter_and_num}]*([{option_range}])$"),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
        # Matches "choice: (A)" and similar formats
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*\(([{option_range}])\)"
        ),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*\[([{option_range}])\]"
        ),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]"
        ),
        re.compile(rf"[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(
            rf"[cC]hoice:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(rf"[cC]hoice:+[^{letter_and_num}]*([{option_range}])$"),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
        # Matches "answer: (A)" and similar formats
        re.compile(
            rf" is[^{potential_letters}]+\(([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(
            rf" is[^{potential_letters}]+\[([{option_range}])\][^{potential_letters}]"
        ),
        re.compile(
            rf" is[^{potential_letters}]+\{{([{option_range}])\}}[^{potential_letters}]"
        ),
        re.compile(
            rf" is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]"
        ),
        re.compile(rf" is[^{potential_letters}]+\(([{option_range}])\)$"),
        re.compile(rf" is[^{potential_letters}]+\[([{option_range}])\]$"),
        re.compile(rf" is[^{potential_letters}]+\{{([{option_range}])\}}$"),
        re.compile(
            rf" is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(rf" is([{option_range}])\)[^{potential_letters}]"),
        re.compile(rf" is([{option_range}])\)$"),
        re.compile(
            rf" is[^{potential_letters}]*[^{letter_and_num}]([{opt_wo_a}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf" is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
        re.compile(rf" is([{opt_wo_a}])[^{letter_and_num}]"),
        re.compile(rf" is([{option_range}])$"),
        re.compile(rf" is[^{potential_letters}]+\(([{option_range}])\)"),
        re.compile(rf" is[^{potential_letters}]+\[([{option_range}])\]"),
        re.compile(rf" is[^{potential_letters}]+\{{([{option_range}])\}}"),
        re.compile(
            rf" is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)"
        ),
        re.compile(rf" is[^{letter_and_num}]*([{option_range}])\)"),
        # Matches "choice (A)" and similar formats
        re.compile(rf"[cC]hoice[^{potential_letters}]*\(([{option_range}])\)"),
        re.compile(rf"[cC]hoice[^{potential_letters}]*\[([{option_range}])\]"),
        re.compile(
            rf"[cC]hoice[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[cC]hoice[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]"
        ),
        re.compile(rf"[cC]hoice[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(
            rf"[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(
            rf"[cC]hoice[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(rf"[cC]hoice[^{letter_and_num}]*([{option_range}])$"),
        re.compile(
            rf"[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
        # Matches "answer (A)" and similar formats
        re.compile(rf"[aA]nswer[^{potential_letters}]*\(([{option_range}])\)"),
        re.compile(rf"[aA]nswer[^{potential_letters}]*\[([{option_range}])\]"),
        re.compile(
            rf"[aA]nswer[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[aA]nswer[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]"
        ),
        re.compile(rf"[aA]nswer[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(
            rf"[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(
            rf"[aA]nswer[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(rf"[aA]nswer[^{letter_and_num}]*([{option_range}])$"),
        re.compile(
            rf"[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
        # Matches "option (A)" and similar formats
        re.compile(rf"[Oo]ption[^{potential_letters}]*\(([{option_range}])\)"),
        re.compile(rf"[Oo]ption[^{potential_letters}]*\[([{option_range}])\]"),
        re.compile(
            rf"[Oo]ption[^{potential_letters}]*\{{([{option_range}])\}}"
        ),
        re.compile(
            rf"[Oo]ption[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]"
        ),
        re.compile(rf"[Oo]ption[^{letter_and_num}]*([{option_range}])\)$"),
        re.compile(
            rf"[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$"
        ),
        re.compile(
            rf"[Oo]ption[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]"
        ),
        re.compile(rf"[Oo]ption[^{letter_and_num}]*([{option_range}])$"),
        re.compile(
            rf"[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^"
            rf"{letter_and_num}]"
        ),
        re.compile(
            rf"[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$"
        ),
    ]

    # Check for matches with additional patterns
    for pattern in additional_patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Define a pattern to identify multiple options in a sequence
    multi_pattern = re.compile(
        rf"[aA][^{potential_letters}]*[bB][^{potential_letters}]*[cC][^{potential_letters}]*[dD]"
    )
    match_multi = multi_pattern.search(completion)
    if match_multi:
        return None

    # Define sliding window patterns to match correct answers within a short text window
    sliding_window_patterns = [
        re.compile(rf"\(([{option_range}])\)"),
        re.compile(rf"\[([{option_range}])\]"),
        re.compile(rf"\{{([{option_range}])\}}"),
        re.compile(rf"[^{letter_and_num}]([{opt_wo_a}])[^{letter_and_num}]"),
    ]

    # Use sliding window approach to find matches within the completion text
    for i in range(len(completion) - 2):
        window = completion[i : i + 3]
        for pattern in sliding_window_patterns:
            match = pattern.search(window)
            if match:
                return match.group(1).upper()

    # If no patterns match, return None
    return None
