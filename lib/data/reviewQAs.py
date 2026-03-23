#!/usr/bin/env python
# coding=utf-8
"""
Canonicalize QA answers for structured question types via LLM reviewer.

For each record whose Question Type is one of the six closed-form types
(Yes/No, True/False, Opposite Statement, Multiple Choice, Minimal Pair,
Choice Verification), an LLM reviewer converts the verbose free-text answer
into the single expected label (Yes/No, True/False, A/B/C/D).

Records with open-ended types (Factual, Extraction, Cloze, etc.) are passed
through unchanged.

Input  : JSON list of exploded records (one QA per record).
Output : Same structure with ``Answer`` replaced by the canonical label
         and the original stored in ``Answer Raw``.
"""

import os
import re
import sys
import json
import asyncio
import logging
from collections import Counter
from datetime import datetime
from argparse import ArgumentParser
from typing import Tuple

from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient


# =============================================================================
# Structured question types that need canonicalization
# =============================================================================

STRUCTURED_TYPES = {
    "True/False",
    "Yes/No QA",
    "Choice Verification",
    "Minimal Pair Discrimination",
    "Opposite Statement (Contradiction)",
    "Multiple Choice QA",
}

STRUCTURED_TYPE_IDS = {2, 3, 5, 7, 11, 12}

# Per-type config: allowed labels + 2-shot few-shot examples showing
# verbose radiology text -> single canonical label.
REVIEWER_CONFIG = {
    "Yes/No QA": {
        "allowed": ["Yes", "No"],
        "examples": [
            {
                "question": "Does the imaging show extensive white matter hyperintensity?",
                "raw_answer": "No, there is no evidence of midline shift, mass effect, mass lesion, ventriculomegaly, or extra-axial collection.",
                "canonical": "No",
            },
            {
                "question": "Are lacunar infarcts identified on MR imaging?",
                "raw_answer": "Yes, there are mild chronic small vessel ischemic changes within the cerebral white matter, and they are not significantly changed since the study from 04/17/2019.",
                "canonical": "Yes",
            },
        ],
    },
    "Opposite Statement (Contradiction)": {
        "allowed": ["Yes", "No"],
        "examples": [
            {
                "question": "Microhemorrhages are visible on MR imaging. Does this match the findings?",
                "raw_answer": "No, the findings are compatible with chronic microhemorrhage due to hemosiderin deposition, not acute hemorrhage.",
                "canonical": "No",
            },
            {
                "question": "There is no evidence of hippocampal atrophy on MR imaging. Is this statement correct?",
                "raw_answer": "Yes, atrophy is present, but the pattern is nonspecific.",
                "canonical": "Yes",
            },
        ],
    },
    "True/False": {
        "allowed": ["True", "False"],
        "examples": [
            {
                "question": "True or False: There is extensive white matter hyperintensity on the imaging.",
                "raw_answer": "False, but multiple sclerosis cannot be completely excluded.",
                "canonical": "False",
            },
            {
                "question": "Is the following statement true or false? Multiple infarcts are evident on MR imaging.",
                "raw_answer": "True. Both gliotic change and edema from venous ischemia are possible causes.",
                "canonical": "True",
            },
        ],
    },
    "Multiple Choice QA": {
        "allowed": ["A", "B", "C", "D"],
        "examples": [
            {
                "question": "What is the appearance of the brain on neuroimaging? (A) Evidence of atrophy (B) Evidence of stroke (C) Normal appearance without pathology (D) Presence of mass lesion",
                "raw_answer": "No worrisome intracranial enhancing lesion is seen as separate from enhancing vessels.",
                "canonical": "C",
            },
            {
                "question": "What is the white matter status? (A) No abnormal signal (B) Mild chronic microangiopathic changes (C) Extensive confluent WMH (D) Demyelinating pattern",
                "raw_answer": "Chronic small vessel ischemic disease, moderate nature",
                "canonical": "B",
            },
        ],
    },
    "Minimal Pair Discrimination": {
        "allowed": ["A", "B"],
        "examples": [
            {
                "question": "Which matches the imaging findings? (A) Microhemorrhages are visible on MR imaging. (B) No microhemorrhages are visible on MR imaging.",
                "raw_answer": "B",
                "canonical": "B",
            },
            {
                "question": "Which is correct? (A) Multiple infarcts are evident on MR imaging. (B) No multiple infarcts are present on MR imaging.",
                "raw_answer": "No evidence of infarction, recent or remote.",
                "canonical": "B",
            },
        ],
    },
    "Choice Verification": {
        "allowed": ["A", "B"],
        "examples": [
            {
                "question": "Which option accurately reflects the imaging findings? (A) Lacunar infarcts are visible on MR imaging. (B) No lacunar infarcts are visible on MR imaging.",
                "raw_answer": "A",
                "canonical": "A",
            },
            {
                "question": "Select the statement that correctly describes the imaging findings: (A) There is extensive white matter hyperintensity. (B) There is no extensive white matter hyperintensity.",
                "raw_answer": "No extensive white matter hyperintensity is present.",
                "canonical": "B",
            },
        ],
    },
}


# =============================================================================
# Logging
# =============================================================================

class CustomStream:
    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, "a") as f:
            f.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


# =============================================================================
# LLM client
# =============================================================================

def create_client():
    return AsyncOpenAI(
        api_key="token-abc123",
        base_url="http://localhost:8000/v1",
        timeout=1200,
        max_retries=10,
        http_client=DefaultAioHttpClient(),
    )


async def get_response(messages, client):
    response = await client.chat.completions.create(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        messages=messages,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
    )
    return response


# =============================================================================
# Reviewer prompt builder
# =============================================================================

def _build_reviewer_prompt(question, raw_answer, qtype_name):
    """Build the LLM messages for canonicalizing one answer."""
    cfg = REVIEWER_CONFIG[qtype_name]
    allowed = cfg["allowed"]
    examples = cfg["examples"]

    allowed_str = " / ".join(allowed)

    few_shot = ""
    for ex in examples:
        few_shot += (
            f"Question: {ex['question']}\n"
            f"Raw Answer: {ex['raw_answer']}\n"
            f"Canonical: {ex['canonical']}\n\n"
        )

    return [
        {
            "role": "system",
            "content": (
                "You are a strict answer-extraction assistant for radiology QA datasets. "
                "Given a question type, a question, and a verbose raw answer, you output "
                f"ONLY the canonical label: one of [{allowed_str}]. "
                "No explanation. No punctuation. Just the label."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question type: {qtype_name}\n"
                f"Allowed labels: [{allowed_str}]\n\n"
                f"Examples:\n{few_shot}"
                f"Now extract the canonical label:\n"
                f"Question: {question}\n"
                f"Raw Answer: {raw_answer}\n"
                f"Canonical:"
            ),
        },
    ]


def _parse_canonical(response_text, allowed):
    """Extract the canonical label from LLM output."""
    text = response_text.strip().rstrip(".").strip()
    up = text.upper()
    for label in allowed:
        if up == label.upper() or up.startswith(label.upper()):
            return label
    for label in allowed:
        if label.upper() in up:
            return label
    return None


# =============================================================================
# Process one QA record
# =============================================================================

async def review_qa(qa, semaphore, client):
    """
    Canonicalize the Answer field of a single QA dict (in-place).

    Returns (status, canonical_or_none).
    """
    qtype_name = qa.get("Question Type", "")
    qtype_id = qa.get("Question Type ID")

    is_structured = (
        qtype_name in STRUCTURED_TYPES
        or (qtype_id is not None and int(qtype_id) in STRUCTURED_TYPE_IDS)
    )
    if not is_structured:
        return "skipped", None

    if qtype_name not in REVIEWER_CONFIG:
        for name, cfg_item in REVIEWER_CONFIG.items():
            pass
        return "skipped", None

    raw_answer = str(qa.get("Answer", "")).strip()
    question = str(qa.get("Question", "")).strip()
    cfg = REVIEWER_CONFIG[qtype_name]
    allowed = cfg["allowed"]

    if raw_answer.upper() in [a.upper() for a in allowed]:
        qa.setdefault("Answer Raw", raw_answer)
        for label in allowed:
            if raw_answer.upper() == label.upper():
                qa["Answer"] = label
                break
        return "already_ok", qa["Answer"]

    qa.setdefault("Answer Raw", raw_answer)

    async with semaphore:
        messages = _build_reviewer_prompt(question, raw_answer, qtype_name)
        resp = await get_response(messages, client)
        llm_out = resp.choices[0].message.content or ""

    canonical = _parse_canonical(llm_out, allowed)
    if canonical is None:
        qa["Answer Canonical Status"] = "unparsed"
        print(f"  UNPARSED: type={qtype_name} raw={raw_answer[:80]} llm={llm_out[:40]}")
        return "unparsed", None

    qa["Answer"] = canonical
    qa["Answer Canonical Status"] = "ok"
    return "ok", canonical


async def process_record(sample, semaphore, client):
    """Process all QAs in a record. Returns the mutated record."""
    for qa in sample.get("QAs", []):
        await review_qa(qa, semaphore, client)
    return sample


# =============================================================================
# Checkpoint helpers
# =============================================================================

def _checkpoint_path(out_dir: str, output_file: str) -> str:
    return os.path.join(out_dir, output_file.replace(".json", ".checkpoint.json"))


def _load_checkpoint(out_dir: str, output_file: str) -> Tuple[set, list]:
    """Load done IDs from checkpoint file and existing records from output file."""
    ckpt = _checkpoint_path(out_dir, output_file)
    full_path = os.path.join(out_dir, output_file)
    done_ids: set = set()
    existing_records: list = []
    if os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            done_ids = set(json.load(f).get("done_ids", []))
        if done_ids and os.path.exists(full_path):
            with open(full_path, encoding="utf-8") as f:
                existing_records = json.load(f)
    return done_ids, existing_records


def _save_checkpoint(out_dir: str, output_file: str, done_ids: set, all_records: list) -> None:
    """Write checkpoint log and update the output JSON with all records so far."""
    with open(_checkpoint_path(out_dir, output_file), "w", encoding="utf-8") as f:
        json.dump({"done_ids": sorted(done_ids)}, f, ensure_ascii=False)
    with open(os.path.join(out_dir, output_file), "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)


# =============================================================================
# Main
# =============================================================================

async def main(args, data, out_dir, output_file):
    # Resume: skip records already in the checkpoint
    done_ids, all_data = _load_checkpoint(out_dir, output_file)
    if done_ids:
        n_total = len(data)
        data = [s for s in data if str(s.get("ID", "")) not in done_ids]
        print(f"Resuming: {len(done_ids)}/{n_total} already done, {len(data)} remaining.")
    else:
        print("No checkpoint found — starting fresh.")

    semaphore = asyncio.Semaphore(args.concurrency)
    client = create_client()

    n_structured = sum(
        1 for rec in data
        for qa in rec.get("QAs", [])
        if qa.get("Question Type", "") in STRUCTURED_TYPES
        or (qa.get("Question Type ID") is not None
            and int(qa.get("Question Type ID")) in STRUCTURED_TYPE_IDS)
    )
    print(f"Records: {len(data)}, Structured QAs to review: {n_structured}\n")

    batch_buf: list = []
    tasks = [process_record(sample, semaphore, client=client) for sample in data]

    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Records reviewed"):
        record = await coro
        all_data.append(record)
        done_ids.add(str(record.get("ID", "")))
        batch_buf.append(record)

        if len(batch_buf) >= 256:
            _save_checkpoint(out_dir, output_file, done_ids, all_data)
            print(f"\nCheckpoint: {len(done_ids)} done.")
            batch_buf = []

    _save_checkpoint(out_dir, output_file, done_ids, all_data)
    print(f"\nSaved {len(all_data)} records → {os.path.join(out_dir, output_file)}")

    stats = Counter()
    for rec in all_data:
        for qa in rec.get("QAs", []):
            s = qa.get("Answer Canonical Status", "passthrough")
            stats[s] += 1
    print(f"\nCanonicalization stats: {dict(stats)}")

    await client.close()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    parser = ArgumentParser(
        description="Canonicalize QA answers for structured question types via LLM reviewer."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input JSON file (exploded, one QA per record).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output filename (default: <input_stem>_reviewed.json).")
    parser.add_argument("--result_dir", type=str, default="RUNNING_LOGS_QA_REVIEW",
                        help="Directory for logs and output files.")
    parser.add_argument("--concurrency", type=int, default=64,
                        help="Max concurrent LLM calls.")
    args = parser.parse_args()

    time_now = datetime.now()
    out_dir = os.path.join(args.result_dir, time_now.strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)

    log_name = time_now.strftime("%H-%M-%S.log.txt")
    log_path = os.path.join(out_dir, log_name)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sys.stdout = CustomStream(log_path, sys.stdout)

    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    output_file = args.output or f"{input_stem}_reviewed.json"

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} records from {args.input}")
    print(f"Output -> {os.path.join(out_dir, output_file)}")
    print(f"Concurrency: {args.concurrency} slots\n")

    asyncio.run(main(args, data, out_dir, output_file))
    sys.stdout = sys.__stdout__
