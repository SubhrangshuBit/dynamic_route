#!/usr/bin/env python
# coding=utf-8
"""
NACC QA type expansion.

For each record in the NACC JSON dataset, takes existing MCQ-format QA entries
(Question + Answer + Answer Text) and rephrases them into all 12 question types
using an async LLM generator + reviewer loop.

Input  : NACC JSON (list of records with QAs[])
Output : Same structure, QAs[] expanded with one entry per (original_qa, question_type).
"""

import os
import re
import sys
import json
import asyncio
import logging
from datetime import datetime
from argparse import ArgumentParser
from typing import Tuple

from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient


# =============================================================================
# Question type definitions
# =============================================================================

question_types = {
    1: {
        "name": "Factual QA",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the condition of the hippocampi on MR imaging?",
                "answer": "There is evidence of hippocampal atrophy."
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the microhemorrhagic status on MR imaging?",
                "answer": "No microhemorrhages are visible."
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the infarct status on MR imaging?",
                "answer": "There is evidence of multiple infarcts."
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What are the findings regarding frontal or anterior temporal lobe volume on structural imaging?",
                "answer": "There is no evidence of frontal or anterior temporal atrophy."
            }
        ]
    },
    2: {
        "name": "Yes/No QA",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Are lacunar infarcts identified on MR imaging?",
                "answer": "Yes"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Does the imaging show extensive white matter hyperintensity?",
                "answer": "No"
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Does MR imaging reveal a single strategic infarct?",
                "answer": "Yes"
            },
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Is hippocampal atrophy present on MR imaging?",
                "answer": "No"
            }
        ]
    },
    3: {
        "name": "Multiple Choice QA",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What is the status of hippocampal volume on MR imaging? (A) Hippocampal atrophy is present (B) Normal hippocampal volume (C) Hippocampal hypertrophy",
                "answer": "A"
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which finding best describes the microhemorrhagic status on MR imaging? (A) Multiple microhemorrhages are present (B) No microhemorrhages are detected (C) Hemorrhagic transformation is seen",
                "answer": "B"
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What type of ischemic finding is observed on MR imaging? (A) No ischemic changes (B) Large territorial infarction (C) Lacunar infarcts (D) Watershed infarction",
                "answer": "C"
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "How should frontal and anterior temporal lobe volume be described on structural imaging? (A) Significant bilateral atrophy (B) Moderate unilateral atrophy (C) Mild volume loss (D) No frontal or anterior temporal atrophy",
                "answer": "D"
            }
        ]
    },
    4: {
        "name": "Classification",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Should hippocampal volume be classified as preserved or atrophic on MR imaging?",
                "answer": "Atrophic"
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Should the brain parenchyma be classified as having lacunar infarcts or no lacunar infarcts on MR imaging?",
                "answer": "No lacunar infarcts"
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Should the imaging findings be classified as showing a strategic infarct or no strategic infarct?",
                "answer": "Strategic infarct"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Should white matter hyperintensity be classified as extensive or not extensive on the imaging?",
                "answer": "Not extensive"
            }
        ]
    },
    5: {
        "name": "True/False",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "True or False: Lacunar infarcts are visible on MR imaging.",
                "answer": "True"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "True or False: There is extensive white matter hyperintensity on the imaging.",
                "answer": "False"
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Is the following statement true or false? Frontal or anterior temporal atrophy is present on structural imaging.",
                "answer": "False"
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Is the following statement true or false? Multiple infarcts are evident on MR imaging.",
                "answer": "True"
            }
        ]
    },
    6: {
        "name": "Extraction",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What abnormality is identified in the hippocampi?",
                "answer": "Hippocampal atrophy."
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "What ischemic finding is observed on MR imaging?",
                "answer": "Lacunar infarcts."
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the microhemorrhagic finding on MR imaging?",
                "answer": "No microhemorrhages are identified."
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "What is the status of frontal or anterior temporal lobe volume on structural imaging?",
                "answer": "No frontal or anterior temporal atrophy."
            }
        ]
    },
    7: {
        "name": "Opposite Statement (Contradiction)",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is no evidence of hippocampal atrophy on MR imaging. Is this statement correct?",
                "answer": "No"
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Microhemorrhages are visible on MR imaging. Does this match the findings?",
                "answer": "No"
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "No single strategic infarct is seen on MR imaging. Is this accurate?",
                "answer": "No"
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Frontal or anterior temporal atrophy is present on structural imaging. Is that correct?",
                "answer": "No"
            }
        ]
    },
    8: {
        "name": "Fill-in-the-Blank",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Fill in: "There is evidence of hippocampal ___ on MR imaging."',
                "answer": "Atrophy"
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Fill in the missing word: "No ___ are visible on MR imaging."',
                "answer": "Microhemorrhages"
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": 'Complete the blank: "There is evidence of multiple ___ on MR imaging."',
                "answer": "Infarcts"
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": 'Fill in: "There is no evidence of frontal or anterior temporal ___ on structural imaging."',
                "answer": "Atrophy"
            }
        ]
    },
    9: {
        "name": "Cloze (Masked Word)",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is evidence of hippocampal [MASK] on MR imaging.",
                "answer": "Atrophy"
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "No lacunar [MASK] are visible on MR imaging.",
                "answer": "Infarcts"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "There is extensive white matter [MASK] on the imaging.",
                "answer": "Hyperintensity"
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "No single strategic [MASK] is seen on MR imaging.",
                "answer": "Infarct"
            }
        ]
    },
    10: {
        "name": "Sentence Completion",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Complete the finding: \"There is evidence of ____ ____ on MR imaging.\"",
                "answer": "Hippocampal atrophy"
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Complete the sentence: \"No ____ are visible on MR imaging.\"",
                "answer": "Microhemorrhages"
            },
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Complete: \"____ ____ are visible on MR imaging.\"",
                "answer": "Lacunar infarcts"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Complete the statement: \"There is no ____ ____ ____ on the imaging.\"",
                "answer": "Extensive white matter hyperintensity"
            }
        ]
    },
    11: {
        "name": "Minimal Pair Discrimination",
        "examples": [
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which is correct according to the imaging? (A) There is evidence of hippocampal atrophy. (B) There is no evidence of hippocampal atrophy.",
                "answer": "A"
            },
            {
                "original_question": "Are there microhemorrhages visible on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which matches the imaging findings? (A) Microhemorrhages are visible on MR imaging. (B) No microhemorrhages are visible on MR imaging.",
                "answer": "B"
            },
            {
                "original_question": "Is there evidence of multiple infarcts on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which is correct? (A) Multiple infarcts are evident on MR imaging. (B) No multiple infarcts are present on MR imaging.",
                "answer": "A"
            },
            {
                "original_question": "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which statement is consistent with the imaging? (A) Frontal or anterior temporal atrophy is present on structural imaging. (B) No frontal or anterior temporal atrophy is present on structural imaging.",
                "answer": "B"
            }
        ]
    },
    12: {
        "name": "Choice Verification",
        "examples": [
            {
                "original_question": "Are there lacunar infarcts visible on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which option accurately reflects the imaging findings? (A) Lacunar infarcts are visible on MR imaging. (B) No lacunar infarcts are visible on MR imaging.",
                "answer": "A"
            },
            {
                "original_question": "Is there extensive white matter hyperintensity on the imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Select the statement that correctly describes the imaging findings: (A) There is extensive white matter hyperintensity. (B) There is no extensive white matter hyperintensity.",
                "answer": "B"
            },
            {
                "original_question": "Is there evidence of a single strategic infarct on MR imaging?",
                "original_answer": "A",
                "original_answer_text": "Yes",
                "question": "Which choice best matches the reported imaging findings? (A) A single strategic infarct is present on MR imaging. (B) No single strategic infarct is present on MR imaging.",
                "answer": "A"
            },
            {
                "original_question": "Is there evidence of hippocampal atrophy on MR imaging?",
                "original_answer": "B",
                "original_answer_text": "No",
                "question": "Which statement accurately describes the hippocampal findings on MR imaging? (A) Hippocampal atrophy is present. (B) No hippocampal atrophy is observed.",
                "answer": "B"
            }
        ]
    }
}

ACTIVE_QUESTION_TYPE_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# Closed-form classification only — aligned with MCQ evaluation objective
# Dropped: 1 (Factual), 2(Yes/No) already done, 6 (Extraction), 8 (Fill-in-Blank), 9 (Cloze), 10 (Sentence Completion)
# Reason: open-ended generation tasks, no discrete answer, reinforce language priors
# ACTIVE_QUESTION_TYPE_IDS = [3, 4, 5, 7, 11, 12]
question_type_ids = ACTIVE_QUESTION_TYPE_IDS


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
        temperature=0.7,
        top_p=0.8,
        max_tokens=8192,
    )
    return response


# =============================================================================
# QA generation for a single (finding, question_type) pair
# =============================================================================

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


async def generate_qa_for_type(original_question: str, original_answer: str,
                                original_answer_text: str, source_variable: str,
                                qtype_id: int, semaphore: asyncio.Semaphore,
                                client=None) -> dict | None:
    """
    Generate and review a single rephrased QA pair of the specified type.

    Takes the original Yes/No QA from the NACC dataset and rephrases it into
    the target question type.  Returns a dict with Question / Answer / metadata,
    or None if not approved after max_attempts.
    """
    async with semaphore:
        qtype_cfg     = question_types[qtype_id]
        qtype_name    = qtype_cfg["name"]
        examples_str  = _format_examples(qtype_cfg["examples"])

        TERMINATION_KEYWORD = "<DECISION>APPROVED</DECISION>"
        max_attempts = 10

        question, answer, response, feedback = "", "", "", None

        for attempt in range(1, max_attempts + 1):

            # ------------------------------------------------------------------
            # Generator
            # ------------------------------------------------------------------
            if feedback is None:
                gen_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a board-certified neuroradiologist. "
                            "Your expertise is in diagnosing and characterizing abnormalities of the brain "
                            "using neuroimaging techniques such as MRI. "
                            "You must provide precise, clinically accurate, and evidence-based information."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Original Yes/No question-answer pair from a neuroimaging dataset "
                            f"(Source imaging evidence: {source_variable}):\n"
                            f"<ORIGINAL_QUESTION>{original_question}</ORIGINAL_QUESTION>\n"
                            f"<ORIGINAL_ANSWER>{original_answer}</ORIGINAL_ANSWER>\n"
                            f"<ORIGINAL_ANSWER_TEXT>{original_answer_text}</ORIGINAL_ANSWER_TEXT>\n\n"
                            "Task: Rephrase this Yes/No QA pair into the target question type below. "
                            "The rephrased QA must convey the same clinical information.\n\n"
                            "Requirements:\n"
                            "1. The rephrased question must be clinically meaningful and explicitly "
                            "framed in relation to neuroimaging data.\n"
                            "2. The rephrased answer must be concise, accurate, and consistent with "
                            "the original answer.\n"
                            f"3. Target question type: {qtype_name}\n"
                            f"   {examples_str}\n"
                            "4. Do NOT introduce new details or speculate beyond the original QA pair.\n\n"
                            "Output format (tags only, no other text):\n"
                            "<QUESTION>Your rephrased question here</QUESTION>\n"
                            "<ANSWER>Your rephrased answer here</ANSWER>"
                        ),
                    },
                ]
            else:
                gen_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a board-certified neuroradiologist. "
                            "Your expertise is in diagnosing and characterizing abnormalities of the brain "
                            "using neuroimaging techniques such as MRI. "
                            "You must provide precise, clinically accurate, and evidence-based information."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Original Yes/No question-answer pair from a neuroimaging dataset "
                            f"(Source imaging evidence: {source_variable}):\n"
                            f"<ORIGINAL_QUESTION>{original_question}</ORIGINAL_QUESTION>\n"
                            f"<ORIGINAL_ANSWER>{original_answer}</ORIGINAL_ANSWER>\n"
                            f"<ORIGINAL_ANSWER_TEXT>{original_answer_text}</ORIGINAL_ANSWER_TEXT>\n\n"
                            f"Previous rephrased QA pair (rejected):\n"
                            f"<QUESTION>{question}</QUESTION>\n"
                            f"<ANSWER>{answer}</ANSWER>\n"
                            f"Reviewer feedback: {feedback}\n\n"
                            "Task: Revise the rephrased QA pair to address the feedback.\n\n"
                            "Requirements:\n"
                            "1. The rephrased question must be clinically meaningful and explicitly "
                            "framed in relation to neuroimaging data.\n"
                            "2. The rephrased answer must be concise, accurate, and consistent with "
                            "the original answer.\n"
                            f"3. Target question type: {qtype_name}\n"
                            f"   {examples_str}\n"
                            "4. Do NOT introduce new details or speculate beyond the original QA pair.\n\n"
                            "Output format (tags only, no other text):\n"
                            "<QUESTION>Your rephrased question here</QUESTION>\n"
                            "<ANSWER>Your rephrased answer here</ANSWER>"
                        ),
                    },
                ]

            gen_response = await get_response(gen_messages, client)
            gen_text = gen_response.choices[0].message.content

            q_match = re.findall(r"<QUESTION>\s*(.*?)\s*</QUESTION>", gen_text, re.DOTALL)
            a_match = re.findall(r"<ANSWER>\s*(.*?)\s*</ANSWER>",    gen_text, re.DOTALL)

            if q_match:
                question = q_match[-1].strip()
            if a_match:
                answer = a_match[-1].strip()

            print(f"  [{source_variable} | type {qtype_id} | attempt {attempt}]")
            print(f"  Original: {original_question[:80]} → {original_answer_text}")
            print(f"  Question: {question}")
            print(f"  Answer  : {answer}\n")

            # ------------------------------------------------------------------
            # Reviewer
            # ------------------------------------------------------------------
            rev_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a board-certified neuroradiologist tasked with rigorously "
                        "reviewing a rephrased question-answer (QA) pair produced by another "
                        "neuroradiologist. Be strict, evidence-based, and clinically precise. "
                        "Do NOT introduce any new clinical facts, do NOT rewrite or generate "
                        "new QAs, and do NOT infer beyond the original QA pair."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original Yes/No question-answer pair from a neuroimaging dataset "
                        f"(Source imaging evidence: {source_variable}):\n"
                        f"<ORIGINAL_QUESTION>{original_question}</ORIGINAL_QUESTION>\n"
                        f"<ORIGINAL_ANSWER>{original_answer}</ORIGINAL_ANSWER>\n"
                        f"<ORIGINAL_ANSWER_TEXT>{original_answer_text}</ORIGINAL_ANSWER_TEXT>\n\n"
                        "Rephrased question-answer pair to review:\n"
                        f"<QUESTION>{question}</QUESTION>\n"
                        f"<ANSWER>{answer}</ANSWER>\n\n"
                        "If the rephrased QA is fully consistent with the original, respond EXACTLY as:\n"
                        "<DECISION>APPROVED</DECISION>\n\n"
                        "If any problem exists, respond EXACTLY as:\n"
                        "<DECISION>REVISION REQUIRED</DECISION>\n"
                        "<FEEDBACK>Your feedback here</FEEDBACK>\n\n"
                        "Rules:\n"
                        "1. Do NOT invent or add new information.\n"
                        "2. Do NOT propose or generate new QAs.\n"
                        "3. Check the rephrased question is answerable given the original QA.\n"
                        "4. Check the rephrased answer is consistent with the original answer "
                        "(no hallucination, no speculation, no contradiction).\n"
                        "5. Use only the required tags with no extra text outside them."
                    ),
                },
            ]
            rev_response = await get_response(rev_messages, client)
            response = rev_response.choices[0].message.content

            fb_match = re.findall(r"<FEEDBACK>\s*(.*?)\s*</FEEDBACK>", response, re.DOTALL)
            feedback = fb_match[-1].strip() if fb_match else None

            print(f"  Reviewer: {response.strip()[:120]}\n")

            if TERMINATION_KEYWORD in response:
                break

        if TERMINATION_KEYWORD not in response:
            print(f"  ✗ Not approved after {max_attempts} attempts — skipping.\n")
            return None

        return {
            "question":     question,
            "answer":       answer,
            "num_attempts": attempt,
        }


# =============================================================================
# Process a single record
# =============================================================================

async def process_record(sample: dict, semaphore: asyncio.Semaphore,
                         client=None) -> dict:
    """
    Expand all QA entries in a single NACC record into the active question types.

    For each original Yes/No QA in sample["QAs"], passes the question, answer,
    and answer text directly to the LLM to rephrase into each target type.
    """
    expanded_qas = []

    for original_qa in sample.get("QAs", []):
        source_variable     = original_qa.get("Source Variable", "")
        variable_definition = original_qa.get("Variable Definition", "")
        original_qtype      = original_qa.get("Question Type", "Multiple Choice QA")
        original_qtype_id   = original_qa.get("Question Type ID", 0)
        orig_question       = (original_qa.get("Question") or "").strip()
        orig_answer         = (original_qa.get("Answer") or "").strip()
        orig_answer_text    = (original_qa.get("Answer Text") or "").strip()

        expanded_qas.append(original_qa)

        active_qtypes = [qid for qid in question_type_ids if qid != original_qtype_id]
        type_coros = [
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
        type_results = await asyncio.gather(*type_coros)

        for qtype_id, result in zip(active_qtypes, type_results):
            if result is None:
                continue

            expanded_qas.append({
                "Source Variable":    source_variable,
                "Variable Definition": variable_definition,
                "Question Type ID":   qtype_id,
                "Question Type":      question_types[qtype_id]["name"],
                "Question":           result["question"],
                "Answer":             result["answer"],
                "Answer Text":        orig_answer_text,
                "Number of Attempts": result["num_attempts"],
            })

    return {
        "ID":            sample.get("ID", ""),
        "3Dimage":       sample.get("3Dimage", []),
        "conversations": sample.get("conversations", []),
        "modality_map":  sample.get("modality_map", {}),
        "QAs":           expanded_qas,
    }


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

async def main(args, data: list, out_dir: str, output_file: str):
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

    n_types = len(question_type_ids)
    print(f"Records: {len(data)}, Types per record: {n_types}, "
          f"Total QA generations: {len(data) * n_types}\n")

    batch_buf: list = []
    tasks = [process_record(sample, semaphore, client=client) for sample in data]

    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Records completed"):
        record = await coro
        all_data.append(record)
        done_ids.add(str(record.get("ID", "")))
        batch_buf.append(record)

        if len(batch_buf) >= 64:
            _save_checkpoint(out_dir, output_file, done_ids, all_data)
            print(f"\nCheckpoint: {len(done_ids)} done.")
            batch_buf = []

    _save_checkpoint(out_dir, output_file, done_ids, all_data)
    print(f"\nSaved {len(all_data)} records → {os.path.join(out_dir, output_file)}")

    await client.close()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    parser = ArgumentParser(description="Expand NACC QA entries into all 12 question types.")
    parser.add_argument("--input",       type=str, required=True,
                        help="Path to input NACC JSON file.")
    parser.add_argument("--output",      type=str, default=None,
                        help="Output filename (default: <input_stem>_expanded.json).")
    parser.add_argument("--result_dir",  type=str, default="RUNNING_LOGS_QA_EXPANSION",
                        help="Directory for logs and output files.")
    parser.add_argument("--concurrency", type=int, default=64,
                        help="Max concurrent LLM calls (generator + reviewer each count as 1).")
    args = parser.parse_args()

    time_now = datetime.now()
    out_dir  = os.path.join(args.result_dir, time_now.strftime("%Y-%m-%d"))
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

    input_stem  = os.path.splitext(os.path.basename(args.input))[0]
    output_file = args.output or f"{input_stem}_expanded.json"

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} records from {args.input}")
    print(f"Output → {os.path.join(out_dir, output_file)}")
    print(f"Concurrency: {args.concurrency} slots\n")

    asyncio.run(main(args, data, out_dir, output_file))
    sys.stdout = sys.__stdout__