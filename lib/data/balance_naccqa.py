import json
import random
from collections import Counter


def balance_dataset(
    input_path: str,
    output_path: str,
    seed: int = 42,
    swap_ratio: float = 0.5,
):
    """
    Balance a binary Yes/No NACC QA dataset by:
      1. Undersampling No samples to match Yes count.
      2. Randomly swapping A<->B on `swap_ratio` fraction of all samples
         so that neither letter is systematically tied to Yes or No.
    """
    random.seed(seed)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ── 1. Flatten to (sample, qa) pairs and split by answer ──────────────────
    yes_pairs = []   # (sample_dict, qa_dict)
    no_pairs  = []

    for sample in data:
        for qa in sample.get("QAs", []):
            answer = qa.get("Answer Text", "").strip().lower()
            if answer == "yes":
                yes_pairs.append((sample, qa))
            elif answer == "no":
                no_pairs.append((sample, qa))

    print(f"Before balancing — Yes: {len(yes_pairs)}  No: {len(no_pairs)}")

    # ── 2. Undersample No to match Yes count ──────────────────────────────────
    no_pairs_sampled = random.sample(no_pairs, len(yes_pairs))

    all_pairs = yes_pairs + no_pairs_sampled
    random.shuffle(all_pairs)

    # ── 3. Rebuild one flat record per (sample, qa) pair ──────────────────────
    swap_indices = set(random.sample(range(len(all_pairs)), int(len(all_pairs) * swap_ratio)))

    output   = []
    answer_counter = Counter()
    letter_counter = Counter()

    for idx, (sample, qa) in enumerate(all_pairs):
        do_swap     = idx in swap_indices
        answer_text = qa["Answer Text"].strip()   # "Yes" or "No"
        is_yes      = answer_text.lower() == "yes"

        if do_swap:
            option_a_text  = "No"
            option_b_text  = "Yes"
            correct_letter = "B" if is_yes else "A"
        else:
            option_a_text  = "Yes"
            option_b_text  = "No"
            correct_letter = "A" if is_yes else "B"

        question_stem = qa["Question"].split("\n(A)")[0].strip()
        new_qa = {
            **qa,
            "Question":    f"{question_stem}\n(A) {option_a_text}\n(B) {option_b_text}",
            "Answer":      correct_letter,
            "Answer Text": answer_text,   # ground-truth meaning unchanged
            "Swapped":     do_swap,
        }

        # One record per QA — same patient can appear multiple times
        output.append({
            **sample,
            "QAs": [new_qa],
        })

        answer_counter[answer_text]    += 1
        letter_counter[correct_letter] += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    total = sum(answer_counter.values())
    print(f"\nAfter balancing — total records: {total}")
    print(f"  Yes: {answer_counter['Yes']}   No: {answer_counter['No']}")
    print(f"  A:   {letter_counter['A']}     B:  {letter_counter['B']}")
    print(f"  Saved {len(output)} records → {output_path}")


if __name__ == "__main__":
    balance_dataset(
        input_path  = "dataset/naccqa/NACC_conversationsQAs_exploded.json",
        output_path = "dataset/naccqa/NACC_conversationsQAs_balanced.json",
        seed        = 42,
        swap_ratio  = 0.5,
    )