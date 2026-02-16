# coding=utf-8

import re
import io
import base64

import random
import torch
import numpy as np
from PIL import Image
# from evaluate import load
# from RaTEScore import RaTEScore


# rouge_metric = load("rouge")
# bertscore_metric = load("bertscore")
# bleu_metric = load("bleu")
# meteor_metric = load("meteor")
# # ratescore = RaTEScore(use_gpu=True if torch.cuda.is_available() else False)
# ratescore = RaTEScore(use_gpu=False)


# def compute_scores_and_save(patient_id, generated, ground_truth):
#     rouge = rouge_metric.compute(predictions=[generated], references=[ground_truth])
#     bert = bertscore_metric.compute(predictions=[generated], references=[ground_truth], lang="en", device="cpu")
#     bleu = bleu_metric.compute(predictions=[generated], references=[[ground_truth]])
#     meteor = meteor_metric.compute(predictions=[generated], references=[ground_truth])
#     rate = ratescore.compute_score([generated], [ground_truth])[0]

#     result = {
#         "ID": patient_id,
#         "Generated": generated,
#         "GroundTruth": ground_truth,
#         "ROUGE_L": rouge["rougeL"],
#         "ROUGE_1": rouge["rouge1"],
#         "ROUGE_2": rouge["rouge2"],
#         "BERTScore_Precision": bert["precision"][0],
#         "BERTScore_Recall": bert["recall"][0],
#         "BERTScore_F1": bert["f1"][0],
#         "BLEU": bleu["bleu"],
#         "METEOR": meteor["meteor"],
#         "RaTE_Score": rate,
#     }
    
#     return result


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed )
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # ensures reproducibility


def pil_to_base64_url(pil_img):
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    base64_img = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{base64_img}"


def select_slices(sample, num_slice):
    keys = list(sample['image'].keys())
    selected = []

    for key, slices in sample['image'].items():
        total_slices = len(slices)
        print(f"The total number of slices for {key} is {total_slices}.")

        if total_slices <= num_slice:
            # Return all slices if we have fewer slices than requested
            selected.append(list(slices))
        else:
            # Generate num_slice indices evenly spaced between 0 and total_slices - 1
            indices = np.linspace(0, total_slices - 1, num_slice, dtype=int)
            selected.append([slices[i] for i in indices])

    return keys, selected


class CustomStream:
    """
    Save all the running logs
    """

    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, 'a') as file:
            file.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


def extract_answer(completion, option_range="a-eA-E"):
    """
    Extract answer ("A", "B", "C", "D", etc.) from the response.
    :param completion: model's response
    :param option_range: range of options to look for (default is 'a-eA-E')
    :return: the best option to the multi-option problem
    """
    # The range of letters to look for (default is '\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097F')
    potential_letters = "\u4e00-\u9fffa-zA-ZÀ-ÖØ-öø-ÿÁÉÍÓÚÜáéíóúüÑñ\u0900-\u097F"

    # Replace asterisks with newlines for better processing
    completion = completion.replace("*", "\n")

    # Determine the last letter in the option range
    last_letter = option_range[-1]

    # Adjust the option range for patterns excluding 'A'
    if last_letter.lower() == 'b':
        opt_wo_a = "bA-B"
    else:
        opt_wo_a = "b-" + last_letter.lower() + "A-" + last_letter.upper()

    # Extend potential letters to include numbers
    letter_and_num = potential_letters + "0-9"

    # Define patterns to match the correct answer format
    patterns = [
        # Matches "A.", "B.", etc. at the beginning of a line
        re.compile(rf'^([{option_range}])\.'),

        # Matches "correct answer is (A)" and similar formats
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect answer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best answer is (A)" and similar formats
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est answer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "correct option is (A)" and similar formats
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect option is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best option is (A)" and similar formats
        re.compile(rf'[bB]est option is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est option is[^{potential_letters}]*([{option_range}])$'),

        # Matches "correct choice is (A)" and similar formats
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]orrect choice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "best choice is (A)" and similar formats
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[bB]est choice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "answer is (A)" and similar formats
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[aA]nswer is[^{potential_letters}]*([{option_range}])$'),

        # Matches "option is (A)" and similar formats
        re.compile(rf'[oO]ption is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[oO]ption is[^{potential_letters}]*([{option_range}])$'),

        # Matches "choice is (A)" and similar formats
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'[cC]hoice is[^{potential_letters}]*([{option_range}])$'),

        # Matches "is: (A)" and similar formats
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),
        # Matches "would be (A)" and similar formats
        re.compile(rf'would be[^{potential_letters}]*\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf'would be[^{potential_letters}]*\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf'would be[^{potential_letters}]*\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(rf'would be[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(
            rf'would be[^{letter_and_num}]*([{opt_wo_a}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'would be[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'would be[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'would be[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(rf'would be[^{potential_letters}]*([{option_range}])\)'),
        re.compile(rf'would be[^{potential_letters}]*([{option_range}])$'),

        # Matches "is (A)" and similar formats
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'is[^{potential_letters}]*:+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'
        ),
        re.compile(rf'is[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),

        # Matches "be (A)" and similar formats
        re.compile(rf'is[^{letter_and_num}]+([{option_range}])\)'),
        re.compile(rf'be[^{letter_and_num}]+([{option_range}])\)'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will'),

        # Matches "(A)" followed by any other characters
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)$'),
        re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]'),
    ]

    # Check for matches with defined patterns
    for pattern in patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Count occurrences of left and right parentheses
    count_left_paren = completion.count('(')
    count_right_paren = completion.count(')')

    # Adjust patterns if right parentheses are more frequent
    if count_right_paren > count_left_paren:
        patterns = [
            # Matches "(A)" followed by any other characters, adjusted for more right parentheses
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf'^[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)'),
            re.compile(rf'^[^{letter_and_num}]*([{option_range}])\)'),
            re.compile(rf':+[^{potential_letters}]*\n+[^{potential_letters}]*([{option_range}])\)'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)[^{potential_letters}]'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)$'),
            re.compile(rf'\n+[^{potential_letters}]*([{option_range}])\)'),
            re.compile(rf'is[^{letter_and_num}]+([{option_range}])\)'),
            re.compile(rf'be[^{letter_and_num}]+([{option_range}])\)'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*is'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*would'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*could'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]*will'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)[^{potential_letters}]'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)$'),
            re.compile(rf':+[^{letter_and_num}]*([{option_range}])\)'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)$'),
            re.compile(rf'[^{letter_and_num}]+([{option_range}])\)[^{potential_letters}]'),
        ]

        # Check for matches with the adjusted patterns
        for pattern in patterns:
            match = pattern.search(completion)
            if match:
                return match.group(1).upper()

    # Define additional patterns to match correct answers
    additional_patterns = [
        # Matches "A"
        re.compile(rf"^[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]*$"),

        # Matches "(A) is", "[A] is", "{A} is", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*is'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*is'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*is'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*is'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*is'),

        # Matches "(A) would", "[A] would", "{A} would", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*would'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*would'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*would'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*would'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*would'),

        # Matches "(A) could", "[A] could", "{A} could", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*could'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*could'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*could'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*could'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*could'),

        # Matches "(A) will", "[A] will", "{A} will", and similar formats
        re.compile(rf'\(([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(rf'\[([{option_range}])\][^{potential_letters}]*will'),
        re.compile(rf'\{{([{option_range}])\}}[^{potential_letters}]*will'),
        re.compile(rf'[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(
            rf'[^{letter_and_num}]([{option_range}])[^{letter_and_num}][^'
            rf'{potential_letters}]*will'
        ),
        re.compile(rf'^([{option_range}])\)[^{potential_letters}]*will'),
        re.compile(rf'^([{option_range}])[^{letter_and_num}][^{potential_letters}]*will'),

        # Matches "option: (A)" and similar formats
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[oO]ption:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "choice: (A)" and similar formats
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice:+[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "answer: (A)" and similar formats
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\][^{potential_letters}]'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}[^{potential_letters}]'),
        re.compile(
            rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^{potential_letters}]'
        ),
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)$'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\]$'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}$'),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(rf' is([{option_range}])\)[^{potential_letters}]'),
        re.compile(rf' is([{option_range}])\)$'),
        re.compile(
            rf' is[^{potential_letters}]*[^{letter_and_num}]([{opt_wo_a}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),
        re.compile(rf' is([{opt_wo_a}])[^{letter_and_num}]'),
        re.compile(rf' is([{option_range}])$'),
        re.compile(rf' is[^{potential_letters}]+\(([{option_range}])\)'),
        re.compile(rf' is[^{potential_letters}]+\[([{option_range}])\]'),
        re.compile(rf' is[^{potential_letters}]+\{{([{option_range}])\}}'),
        re.compile(rf' is[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)'),
        re.compile(rf' is[^{letter_and_num}]*([{option_range}])\)'),

        # Matches "choice (A)" and similar formats
        re.compile(rf'[cC]hoice[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[cC]hoice[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[cC]hoice[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[cC]hoice[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[cC]hoice[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[cC]hoice[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "answer (A)" and similar formats
        re.compile(rf'[aA]nswer[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[aA]nswer[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[aA]nswer[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[aA]nswer[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[aA]nswer[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'),
        re.compile(rf'[aA]nswer[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[aA]nswer[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),

        # Matches "option (A)" and similar formats
        re.compile(rf'[Oo]ption[^{potential_letters}]*\(([{option_range}])\)'),
        re.compile(rf'[Oo]ption[^{potential_letters}]*\[([{option_range}])\]'),
        re.compile(rf'[Oo]ption[^{potential_letters}]*\{{([{option_range}])\}}'),
        re.compile(
            rf'[Oo]ption[^{letter_and_num}]*([{option_range}])\)[^{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{letter_and_num}]*([{option_range}])\)$'),
        re.compile(
            rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])\)$'),
        re.compile(
            rf'[Oo]ption[^{letter_and_num}]*([{option_range}])[^{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{letter_and_num}]*([{option_range}])$'),
        re.compile(
            rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])[^'
            rf'{letter_and_num}]'
        ),
        re.compile(rf'[Oo]ption[^{potential_letters}]*[^{letter_and_num}]([{option_range}])$'),
    ]

    # Check for matches with additional patterns
    for pattern in additional_patterns:
        match = pattern.search(completion)
        if match:
            return match.group(1).upper()

    # Define a pattern to identify multiple options in a sequence
    multi_pattern = re.compile(
        rf'[aA][^{potential_letters}]*[bB][^{potential_letters}]*[cC][^{potential_letters}]*[dD]')
    match_multi = multi_pattern.search(completion)
    if match_multi:
        return None

    # Define sliding window patterns to match correct answers within a short text window
    sliding_window_patterns = [
        re.compile(rf'\(([{option_range}])\)'),
        re.compile(rf'\[([{option_range}])\]'),
        re.compile(rf'\{{([{option_range}])\}}'),
        re.compile(
            rf'[^{letter_and_num}]([{opt_wo_a}])[^{letter_and_num}]'),
    ]

    # Use sliding window approach to find matches within the completion text
    for i in range(len(completion) - 2):
        window = completion[i:i + 3]
        for pattern in sliding_window_patterns:
            match = pattern.search(window)
            if match:
                return match.group(1).upper()

    # If no patterns match, return None
    return None
