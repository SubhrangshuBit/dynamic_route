#!/usr/bin/env python
# coding=utf-8
"""
NACC QA type operations.

Subcommands
-----------
expand
    Expand each MCQ-format QA entry in a NACC JSON dataset into all 12 question
    types using an async LLM generator + reviewer loop.
    Input  : NACC JSON (records with QAs[])
    Output : Same structure with QAs[] expanded to one entry per question type.

review
    Canonicalize verbose free-text answers for six closed-form question types
    (Yes/No, True/False, Opposite Statement, Multiple Choice, Minimal Pair,
    Choice Verification) into single discrete labels via LLM reviewer.
    Records with open-ended types are passed through unchanged.
    Input  : JSON list of exploded records (one QA per record).
    Output : Same structure with Answer replaced by the canonical label.

Usage:
    python lib/data/qa_types.py expand --input  dataset/naccqa/NACC_conversationsQAs_exploded.json
    python lib/data/qa_types.py review --input  <expanded_output>.json
"""

import os
import re
import sys
import json
import asyncio
import logging
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from typing import Tuple

from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient

# =============================================================================
# Shared — LLM client and logging helper
# =============================================================================


def create_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="token-abc123",
        base_url="http://localhost:8000/v1",
        timeout=1200,
        max_retries=10,
        http_client=DefaultAioHttpClient(),
    )


class CustomStream:
    """Tee stdout to both console and a log file."""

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
# Shared — checkpoint helpers
# =============================================================================


def _checkpoint_path(out_dir: str, output_file: str) -> str:
    return os.path.join(
        out_dir, output_file.replace(".json", ".checkpoint.json")
    )


def _load_checkpoint(out_dir: str, output_file: str) -> Tuple[set, list]:
    ckpt = _checkpoint_path(out_dir, output_file)
    full_path = os.path.join(out_dir, output_file)
    done_ids: set = set()
    existing: list = []
    if os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            done_ids = set(json.load(f).get("done_ids", []))
        if done_ids and os.path.exists(full_path):
            with open(full_path, encoding="utf-8") as f:
                existing = json.load(f)
    return done_ids, existing


def _save_checkpoint(
    out_dir: str, output_file: str, done_ids: set, all_records: list
) -> None:
    with open(
        _checkpoint_path(out_dir, output_file), "w", encoding="utf-8"
    ) as f:
        json.dump({"done_ids": sorted(done_ids)}, f, ensure_ascii=False)
    with open(os.path.join(out_dir, output_file), "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)


# =============================================================================
# Expand subcommand — question type definitions
# =============================================================================

QUESTION_TYPES = {
    1: {
        "name": "Factual QA",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the condition of the hippocampi on MR imaging?",
                "answer": "There is evidence of hippocampal atrophy.",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the microhemorrhagic status on MR imaging?",
                "answer": "No microhemorrhages are visible.",
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the infarct status on MR imaging?",
                "answer": "There is evidence of multiple infarcts.",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What are the findings regarding frontal or anterior temporal lobe volume on structural imaging?",
                "answer": "There is no evidence of frontal or anterior temporal atrophy.",
            },
        ],
    },
    2: {
        "name": "Yes/No QA",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Are lacunar infarcts identified on MR imaging?",
                "answer": "Yes",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Does the imaging show extensive white matter hyperintensity?",
                "answer": "No",
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Does MR imaging reveal a single strategic infarct?",
                "answer": "Yes",
            },
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Is hippocampal atrophy present on MR imaging?",
                "answer": "No",
            },
        ],
    },
    3: {
        "name": "Multiple Choice QA",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the status of hippocampal volume on MR imaging? (A) Hippocampal atrophy is present (B) Normal hippocampal volume (C) Hippocampal hypertrophy",
                "answer": "A",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which finding best describes the microhemorrhagic status on MR imaging? (A) Multiple microhemorrhages are present (B) No microhemorrhages are detected (C) Hemorrhagic transformation is seen",
                "answer": "B",
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What type of ischemic finding is observed on MR imaging? (A) No ischemic changes (B) Large territorial infarction (C) Lacunar infarcts (D) Watershed infarction",
                "answer": "C",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "How should frontal and anterior temporal lobe volume be described on structural imaging? (A) Significant bilateral atrophy (B) Moderate unilateral atrophy (C) Mild volume loss (D) No frontal or anterior temporal atrophy",
                "answer": "D",
            },
        ],
    },
    4: {
        "name": "Classification",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Should hippocampal volume be classified as preserved or atrophic on MR imaging?",
                "answer": "Atrophic",
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Should the brain parenchyma be classified as having lacunar infarcts or no lacunar infarcts on MR imaging?",
                "answer": "No lacunar infarcts",
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Should the imaging findings be classified as showing a strategic infarct or no strategic infarct?",
                "answer": "Strategic infarct",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Should white matter hyperintensity be classified as extensive or not extensive on the imaging?",
                "answer": "Not extensive",
            },
        ],
    },
    5: {
        "name": "True/False",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "True or False: Lacunar infarcts are visible on MR imaging.",
                "answer": "True",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "True or False: There is extensive white matter hyperintensity on the imaging.",
                "answer": "False",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Is the following statement true or false? Frontal or anterior temporal atrophy is present on structural imaging.",
                "answer": "False",
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Is the following statement true or false? Multiple infarcts are evident on MR imaging.",
                "answer": "True",
            },
        ],
    },
    6: {
        "name": "Extraction",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What abnormality is identified in the hippocampi?",
                "answer": "Hippocampal atrophy.",
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What ischemic finding is observed on MR imaging?",
                "answer": "Lacunar infarcts.",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the microhemorrhagic finding on MR imaging?",
                "answer": "No microhemorrhages are identified.",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the status of frontal or anterior temporal lobe volume on structural imaging?",
                "answer": "No frontal or anterior temporal atrophy.",
            },
        ],
    },
    7: {
        "name": "Opposite Statement (Contradiction)",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is no evidence of hippocampal atrophy on MR imaging. Is this statement correct?",
                "answer": "No",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Microhemorrhages are visible on MR imaging. Does this match the findings?",
                "answer": "No",
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "No single strategic infarct is seen on MR imaging. Is this accurate?",
                "answer": "No",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Frontal or anterior temporal atrophy is present on structural imaging. Is that correct?",
                "answer": "No",
            },
        ],
    },
    8: {
        "name": "Fill-in-the-Blank",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Fill in: "There is evidence of hippocampal ___ on MR imaging."',
                "answer": "Atrophy",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Fill in the missing word: "No ___ are visible on MR imaging."',
                "answer": "Microhemorrhages",
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Complete the blank: "There is evidence of multiple ___ on MR imaging."',
                "answer": "Infarcts",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Fill in: "There is no evidence of frontal or anterior temporal ___ on structural imaging."',
                "answer": "Atrophy",
            },
        ],
    },
    9: {
        "name": "Cloze (Masked Word)",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is evidence of hippocampal [MASK] on MR imaging.",
                "answer": "Atrophy",
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "No lacunar [MASK] are visible on MR imaging.",
                "answer": "Infarcts",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is extensive white matter [MASK] on the imaging.",
                "answer": "Hyperintensity",
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "No single strategic [MASK] is seen on MR imaging.",
                "answer": "Infarct",
            },
        ],
    },
    10: {
        "name": "Sentence Completion",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Complete the finding: "There is evidence of ____ ____ on MR imaging."',
                "answer": "Hippocampal atrophy",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Complete the sentence: "No ____ are visible on MR imaging."',
                "answer": "Microhemorrhages",
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Complete: "____ ____ are visible on MR imaging."',
                "answer": "Lacunar infarcts",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Complete the statement: "There is no ____ ____ ____ on the imaging."',
                "answer": "Extensive white matter hyperintensity",
            },
        ],
    },
    11: {
        "name": "Minimal Pair Discrimination",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which is correct according to the imaging? (A) There is evidence of hippocampal atrophy. (B) There is no evidence of hippocampal atrophy.",
                "answer": "A",
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which matches the imaging findings? (A) Microhemorrhages are visible on MR imaging. (B) No microhemorrhages are visible on MR imaging.",
                "answer": "B",
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which is correct? (A) Multiple infarcts are evident on MR imaging. (B) No multiple infarcts are present on MR imaging.",
                "answer": "A",
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which statement is consistent with the imaging? (A) Frontal or anterior temporal atrophy is present on structural imaging. (B) No frontal or anterior temporal atrophy is present on structural imaging.",
                "answer": "B",
            },
        ],
    },
    12: {
        "name": "Choice Verification",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which option accurately reflects the imaging findings? (A) Lacunar infarcts are visible on MR imaging. (B) No lacunar infarcts are visible on MR imaging.",
                "answer": "A",
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Select the statement that correctly describes the imaging findings: (A) There is extensive white matter hyperintensity. (B) There is no extensive white matter hyperintensity.",
                "answer": "B",
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which choice best matches the reported imaging findings? (A) A single strategic infarct is present on MR imaging. (B) No single strategic infarct is present on MR imaging.",
                "answer": "A",
            },
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which statement accurately describes the hippocampal findings on MR imaging? (A) Hippocampal atrophy is present. (B) No hippocampal atrophy is observed.",
                "answer": "B",
            },
        ],
    },
}

ACTIVE_QUESTION_TYPE_IDS = list(QUESTION_TYPES.keys())  # all 12 types


# =============================================================================
# Expand subcommand — LLM calls and generation loop
# =============================================================================


async def _call_expand(messages, client) -> str:
    response = await client.chat.completions.create(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        messages=messages,
        temperature=0.7,
        top_p=0.8,
        max_tokens=8192,
    )
    return response.choices[0].message.content


def _format_examples(examples: list) -> str:
    out = "<EXAMPLES>\n\n"
    for ex in examples:
        out += (
            f"<ORIGINAL_QUESTION>{ex['original_question']}</ORIGINAL_QUESTION>\n"
            f"<ORIGINAL_ANSWER>{ex['original_answer']}</ORIGINAL_ANSWER>\n"
            f"<ORIGINAL_ANSWER_TEXT>{ex['original_answer_text']}</ORIGINAL_ANSWER_TEXT>\n"
            f"<REPHRASED_QUESTION>{ex['question']}</REPHRASED_QUESTION>\n"
            f"<REPHRASED_ANSWER>{ex['answer']}</REPHRASED_ANSWER>\n\n"
        )
    out += "</EXAMPLES>"
    return out


async def generate_qa_for_type(
    original_question: str,
    original_answer: str,
    original_answer_text: str,
    source_variable: str,
    qtype_id: int,
    semaphore: asyncio.Semaphore,
    client,
) -> dict | None:
    """Generate and review a single rephrased QA of the specified type."""
    async with semaphore:
        qtype_cfg = QUESTION_TYPES[qtype_id]
        qtype_name = qtype_cfg["name"]
        examples_str = _format_examples(qtype_cfg["examples"])
        APPROVED = "<DECISION>APPROVED</DECISION>"
        max_attempts = 10

        question, answer, response, feedback = "", "", "", None
        base_content = (
            f"Original Yes/No question-answer pair from a neuroimaging dataset "
            f"(Source imaging evidence: {source_variable}):\n"
            f"<ORIGINAL_QUESTION>{original_question}</ORIGINAL_QUESTION>\n"
            f"<ORIGINAL_ANSWER>{original_answer}</ORIGINAL_ANSWER>\n"
            f"<ORIGINAL_ANSWER_TEXT>{original_answer_text}</ORIGINAL_ANSWER_TEXT>\n\n"
        )
        task_content = (
            "Task: Rephrase this Yes/No QA pair into the target question type below. "
            "The rephrased QA must convey the same clinical information.\n\n"
            "Requirements:\n"
            "1. The rephrased question must be clinically meaningful and explicitly "
            "framed in relation to neuroimaging data.\n"
            "2. The rephrased answer must be concise, accurate, and consistent with the original.\n"
            f"3. Target question type: {qtype_name}\n"
            f"   {examples_str}\n"
            "4. Do NOT introduce new details or speculate beyond the original QA pair.\n\n"
            "Output format (tags only, no other text):\n"
            "<QUESTION>Your rephrased question here</QUESTION>\n"
            "<ANSWER>Your rephrased answer here</ANSWER>"
        )
        system_msg = {
            "role": "system",
            "content": (
                "You are a board-certified neuroradiologist. "
                "Your expertise is in diagnosing and characterizing abnormalities of the brain "
                "using neuroimaging techniques such as MRI. "
                "You must provide precise, clinically accurate, and evidence-based information."
            ),
        }
        reviewer_system = {
            "role": "system",
            "content": (
                "You are a board-certified neuroradiologist tasked with rigorously reviewing "
                "a rephrased QA pair. Be strict, evidence-based, and clinically precise. "
                "Do NOT introduce new clinical facts or generate new QAs."
            ),
        }

        for attempt in range(1, max_attempts + 1):
            if feedback is None:
                user_content = base_content + task_content
            else:
                user_content = (
                    base_content + f"Previous rephrased QA pair (rejected):\n"
                    f"<QUESTION>{question}</QUESTION>\n"
                    f"<ANSWER>{answer}</ANSWER>\n"
                    f"Reviewer feedback: {feedback}\n\n"
                    "Task: Revise the rephrased QA pair to address the feedback.\n\n"
                    "Requirements:\n"
                    "1. The rephrased question must be clinically meaningful and explicitly "
                    "framed in relation to neuroimaging data.\n"
                    "2. The rephrased answer must be concise, accurate, and consistent with the original.\n"
                    f"3. Target question type: {qtype_name}\n"
                    f"   {examples_str}\n"
                    "4. Do NOT introduce new details or speculate beyond the original QA pair.\n\n"
                    "Output format (tags only, no other text):\n"
                    "<QUESTION>Your rephrased question here</QUESTION>\n"
                    "<ANSWER>Your rephrased answer here</ANSWER>"
                )

            gen_text = await _call_expand(
                [system_msg, {"role": "user", "content": user_content}], client
            )

            q_match = re.findall(
                r"<QUESTION>\s*(.*?)\s*</QUESTION>", gen_text, re.DOTALL
            )
            a_match = re.findall(
                r"<ANSWER>\s*(.*?)\s*</ANSWER>", gen_text, re.DOTALL
            )
            if q_match:
                question = q_match[-1].strip()
            if a_match:
                answer = a_match[-1].strip()

            print(
                f"  [{source_variable} | type {qtype_id} | attempt {attempt}]"
            )
            print(
                f"  Original: {original_question[:80]} → {original_answer_text}"
            )
            print(f"  Question: {question}")
            print(f"  Answer  : {answer}\n")

            rev_text = await _call_expand(
                [
                    reviewer_system,
                    {
                        "role": "user",
                        "content": (
                            base_content + f"Rephrased QA to review:\n"
                            f"<QUESTION>{question}</QUESTION>\n"
                            f"<ANSWER>{answer}</ANSWER>\n\n"
                            "If fully consistent, respond EXACTLY:\n"
                            "<DECISION>APPROVED</DECISION>\n\n"
                            "If any problem exists, respond EXACTLY:\n"
                            "<DECISION>REVISION REQUIRED</DECISION>\n"
                            "<FEEDBACK>Your feedback here</FEEDBACK>\n\n"
                            "Rules:\n"
                            "1. Do NOT invent or add new information.\n"
                            "2. Do NOT propose or generate new QAs.\n"
                            "3. Check the rephrased question is answerable given the original QA.\n"
                            "4. Check the rephrased answer is consistent with the original.\n"
                            "5. Use only the required tags with no extra text outside them."
                        ),
                    },
                ],
                client,
            )
            response = rev_text
            fb_match = re.findall(
                r"<FEEDBACK>\s*(.*?)\s*</FEEDBACK>", response, re.DOTALL
            )
            feedback = fb_match[-1].strip() if fb_match else None

            print(f"  Reviewer: {response.strip()[:120]}\n")

            if APPROVED in response:
                break

        if APPROVED not in response:
            print(
                f"  Not approved after {max_attempts} attempts — skipping.\n"
            )
            return None

        return {
            "question": question,
            "answer": answer,
            "num_attempts": attempt,
        }


async def expand_record(
    sample: dict, semaphore: asyncio.Semaphore, client
) -> dict:
    """Expand all QA entries in a single NACC record into the active question types."""
    expanded_qas = []

    for original_qa in sample.get("QAs", []):
        source_variable = original_qa.get("Source Variable", "")
        variable_definition = original_qa.get("Variable Definition", "")
        original_qtype_id = original_qa.get("Question Type ID", 0)
        orig_question = (original_qa.get("Question") or "").strip()
        orig_answer = (original_qa.get("Answer") or "").strip()
        orig_answer_text = (original_qa.get("Answer Text") or "").strip()

        expanded_qas.append(original_qa)

        active_qtypes = [
            qid for qid in ACTIVE_QUESTION_TYPE_IDS if qid != original_qtype_id
        ]
        type_results = await asyncio.gather(
            *[
                generate_qa_for_type(
                    original_question=orig_question,
                    original_answer=orig_answer,
                    original_answer_text=orig_answer_text,
                    source_variable=variable_definition,
                    qtype_id=qid,
                    semaphore=semaphore,
                    client=client,
                )
                for qid in active_qtypes
            ]
        )

        for qtype_id, result in zip(active_qtypes, type_results):
            if result is None:
                continue
            expanded_qas.append(
                {
                    "Source Variable": source_variable,
                    "Variable Definition": variable_definition,
                    "Question Type ID": qtype_id,
                    "Question Type": QUESTION_TYPES[qtype_id]["name"],
                    "Question": result["question"],
                    "Answer": result["answer"],
                    "Answer Text": orig_answer_text,
                    "Number of Attempts": result["num_attempts"],
                }
            )

    return {
        "ID": sample.get("ID", ""),
        "3Dimage": sample.get("3Dimage", []),
        "conversations": sample.get("conversations", []),
        "modality_map": sample.get("modality_map", {}),
        "QAs": expanded_qas,
    }


# =============================================================================
# Review subcommand — answer canonicalization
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
                "raw_answer": "Yes, there are mild chronic small vessel ischemic changes within the cerebral white matter.",
                "canonical": "Yes",
            },
        ],
    },
    "Opposite Statement (Contradiction)": {
        "allowed": ["Yes", "No"],
        "examples": [
            {
                "question": "Microhemorrhages are visible on MR imaging. Does this match the findings?",
                "raw_answer": "No, the findings are compatible with chronic microhemorrhage due to hemosiderin deposition.",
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


async def _call_review(messages, client) -> str:
    response = await client.chat.completions.create(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        messages=messages,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
    )
    return response.choices[0].message.content


def _build_reviewer_prompt(
    question: str, raw_answer: str, qtype_name: str
) -> list:
    cfg = REVIEWER_CONFIG[qtype_name]
    allowed_str = " / ".join(cfg["allowed"])
    few_shot = "".join(
        f"Question: {ex['question']}\nRaw Answer: {ex['raw_answer']}\nCanonical: {ex['canonical']}\n\n"
        for ex in cfg["examples"]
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


def _parse_canonical(response_text: str, allowed: list) -> str | None:
    text = response_text.strip().rstrip(".").strip()
    up = text.upper()
    for label in allowed:
        if up == label.upper() or up.startswith(label.upper()):
            return label
    for label in allowed:
        if label.upper() in up:
            return label
    return None


async def review_qa(qa: dict, semaphore: asyncio.Semaphore, client) -> tuple:
    """Canonicalize the Answer field of a single QA dict (in-place)."""
    qtype_name = qa.get("Question Type", "")
    qtype_id = qa.get("Question Type ID")
    is_structured = qtype_name in STRUCTURED_TYPES or (
        qtype_id is not None and int(qtype_id) in STRUCTURED_TYPE_IDS
    )
    if not is_structured or qtype_name not in REVIEWER_CONFIG:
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
        llm_out = await _call_review(messages, client)

    canonical = _parse_canonical(llm_out, allowed)
    if canonical is None:
        qa["Answer Canonical Status"] = "unparsed"
        print(
            f"  UNPARSED: type={qtype_name} raw={raw_answer[:80]} llm={llm_out[:40]}"
        )
        return "unparsed", None

    qa["Answer"] = canonical
    qa["Answer Canonical Status"] = "ok"
    return "ok", canonical


async def review_record(
    sample: dict, semaphore: asyncio.Semaphore, client
) -> dict:
    """Canonicalize all QAs in a record."""
    for qa in sample.get("QAs", []):
        await review_qa(qa, semaphore, client)
    return sample


# =============================================================================
# Entry points
# =============================================================================


async def main_expand(
    args, data: list, out_dir: str, output_file: str
) -> None:
    done_ids, all_data = _load_checkpoint(out_dir, output_file)
    if done_ids:
        n_total = len(data)
        data = [s for s in data if str(s.get("ID", "")) not in done_ids]
        print(
            f"Resuming: {len(done_ids)}/{n_total} already done, {len(data)} remaining."
        )
    else:
        print("No checkpoint found — starting fresh.")

    semaphore = asyncio.Semaphore(args.concurrency)
    client = create_client()
    print(
        f"Records: {len(data)}, Types per QA: {len(ACTIVE_QUESTION_TYPE_IDS)}\n"
    )

    batch_buf: list = []
    tasks = [
        expand_record(sample, semaphore, client=client) for sample in data
    ]
    for coro in tqdm_asyncio.as_completed(
        tasks, total=len(tasks), desc="Records completed"
    ):
        record = await coro
        all_data.append(record)
        done_ids.add(str(record.get("ID", "")))
        batch_buf.append(record)
        if len(batch_buf) >= 64:
            _save_checkpoint(out_dir, output_file, done_ids, all_data)
            print(f"\nCheckpoint: {len(done_ids)} done.")
            batch_buf = []

    _save_checkpoint(out_dir, output_file, done_ids, all_data)
    print(
        f"\nSaved {len(all_data)} records → {os.path.join(out_dir, output_file)}"
    )
    await client.close()


async def main_review(
    args, data: list, out_dir: str, output_file: str
) -> None:
    done_ids, all_data = _load_checkpoint(out_dir, output_file)
    if done_ids:
        n_total = len(data)
        data = [s for s in data if str(s.get("ID", "")) not in done_ids]
        print(
            f"Resuming: {len(done_ids)}/{n_total} already done, {len(data)} remaining."
        )
    else:
        print("No checkpoint found — starting fresh.")

    semaphore = asyncio.Semaphore(args.concurrency)
    client = create_client()

    n_structured = sum(
        1
        for rec in data
        for qa in rec.get("QAs", [])
        if qa.get("Question Type", "") in STRUCTURED_TYPES
        or (
            qa.get("Question Type ID") is not None
            and int(qa.get("Question Type ID")) in STRUCTURED_TYPE_IDS
        )
    )
    print(f"Records: {len(data)}, Structured QAs to review: {n_structured}\n")

    batch_buf: list = []
    tasks = [
        review_record(sample, semaphore, client=client) for sample in data
    ]
    for coro in tqdm_asyncio.as_completed(
        tasks, total=len(tasks), desc="Records reviewed"
    ):
        record = await coro
        all_data.append(record)
        done_ids.add(str(record.get("ID", "")))
        batch_buf.append(record)
        if len(batch_buf) >= 256:
            _save_checkpoint(out_dir, output_file, done_ids, all_data)
            print(f"\nCheckpoint: {len(done_ids)} done.")
            batch_buf = []

    _save_checkpoint(out_dir, output_file, done_ids, all_data)
    print(
        f"\nSaved {len(all_data)} records → {os.path.join(out_dir, output_file)}"
    )

    stats = Counter()
    for rec in all_data:
        for qa in rec.get("QAs", []):
            stats[qa.get("Answer Canonical Status", "passthrough")] += 1
    print(f"\nCanonicalization stats: {dict(stats)}")
    await client.close()


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = ArgumentParser(description="NACC QA type operations.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("expand", help="Expand QAs into all 12 question types.")
    e.add_argument("--input", required=True, help="Input NACC JSON file.")
    e.add_argument(
        "--output",
        default=None,
        help="Output filename (default: <stem>_expanded.json).",
    )
    e.add_argument("--result_dir", default="RUNNING_LOGS_QA_EXPANSION")
    e.add_argument("--concurrency", type=int, default=64)

    r = sub.add_parser(
        "review", help="Canonicalize answers for structured question types."
    )
    r.add_argument("--input", required=True, help="Input JSON file.")
    r.add_argument(
        "--output",
        default=None,
        help="Output filename (default: <stem>_reviewed.json).",
    )
    r.add_argument("--result_dir", default="RUNNING_LOGS_QA_REVIEW")
    r.add_argument("--concurrency", type=int, default=64)

    args = parser.parse_args()

    time_now = datetime.now()
    out_dir = os.path.join(args.result_dir, time_now.strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)

    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    suffix = "_expanded.json" if args.cmd == "expand" else "_reviewed.json"
    output_file = args.output or f"{input_stem}{suffix}"

    log_path = os.path.join(out_dir, time_now.strftime("%H-%M-%S.log"))
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    sys.stdout = CustomStream(log_path, sys.stdout)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} records from {args.input}")
    print(f"Output → {os.path.join(out_dir, output_file)}\n")

    if args.cmd == "expand":
        asyncio.run(main_expand(args, data, out_dir, output_file))
    else:
        asyncio.run(main_review(args, data, out_dir, output_file))

    sys.stdout = sys.__stdout__
