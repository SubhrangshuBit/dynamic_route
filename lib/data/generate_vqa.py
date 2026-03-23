#!/usr/bin/env python
# coding=utf-8
"""
Step 3 — Multi-Granularity VQA Generation.

Reads condition_assignments.json (output of parse_reports.py) and generates
VQA pairs at four tiers of cognitive complexity using Qwen3-Next-80B via the
async generator + reviewer loop.

Tier 1 — Binary Detection      (~40%): closed-ended presence/absence
Tier 2 — Localization          (~25%): spatial identification of findings
Tier 3 — Characterization      (~20%): morphological feature description
Tier 4 — Clinical Reasoning    (~15%): multi-finding integration

For each positive study:
  - Generates tier-appropriate questions for its confirmed condition(s)
  - Generates Tier-1 NEGATIVE questions for conditions the study does NOT have

Output format matches RadiologyDataset / pipeline format:
  {ID, 3Dimage, conversations, modality_map, QAs[]}

Run:
    python lib/data/generate_vqa.py \\
        --input  dataset/condition_assignments.json \\
        --output dataset/vqa_pairs.json \\
        --concurrency 64
"""

import os
import re
import sys
import json
import asyncio
import logging
from datetime import datetime
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import Tuple

from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient

sys.path.insert(0, str(Path(__file__).parent.parent))
from prompt_file import SYSTEM_PROMPT_VQA_GENERATOR, SYSTEM_PROMPT_VQA_REVIEWER


# =============================================================================
# Tier definitions
# =============================================================================

TIERS = {
    1: {
        "name":   "Binary Detection",
        "weight": 0.40,
        "description": (
            "Generate a closed-ended binary presence/absence question about the specific finding. "
            "The question must be answerable with Yes or No. "
        ),
        "answer_format": "Yes or No (one word only).",
    },
    2: {
        "name":   "Localization",
        "weight": 0.25,
        "description": (
            "Generate a question asking WHERE in the brain the finding is located. "
            "The answer must name the specific anatomical region(s) from the report."
        ),
        "answer_format": "Anatomical region(s), concise (≤15 words).",
    },
    3: {
        "name":   "Characterization",
        "weight": 0.20,
        "description": (
            "Generate a question asking about the morphological or qualitative features of the finding "
            "(e.g. distribution pattern, severity, symmetry, signal characteristics). "
            "Answer should describe the imaging features mentioned in the report."
        ),
        "answer_format": "Descriptive phrase directly from the report findings (≤30 words).",
    },
    4: {
        "name":   "Clinical Reasoning",
        "weight": 0.15,
        "description": (
            "Generate a question requiring integration of multiple findings or clinical context, "
            "such as differential diagnosis, acuity (acute vs chronic), or overall interpretation. "
            "The answer requires combining at least two findings."
        ),
        "answer_format": "Clinical reasoning answer (1-2 sentences, grounded in report).",
    },
}

# Condition descriptions aligned with configs/gh.yaml label vocabulary
CONDITION_DESCRIPTIONS = {
    "HEM": "hemorrhage or microhemorrhage (blood products, hemosiderin deposition, susceptibility artifact)",
    "TUM": "tumor, mass lesion, or abnormal enhancement (meningioma, metastasis, dural thickening, mass effect)",
    "MS":  "demyelinating lesion(s) consistent with multiple sclerosis",
    "SVD": "small vessel disease, white matter hyperintensities, lacunar infarcts, or microvascular ischemic changes",
    "ATR": "cerebral, cortical, or hippocampal atrophy / volume loss (including gliosis)",
}

# Tier → Question Type ID mapping (best semantic fit to the 12-type taxonomy)
_QTYPE_FOR_TIER = {1: 2, 2: 6, 3: 1, 4: 1}


# =============================================================================
# LLM client
# =============================================================================

def create_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="token-abc123",
        base_url="http://localhost:8000/v1",
        timeout=1200,
        max_retries=5,
        http_client=DefaultAioHttpClient(),
    )


async def call_llm(messages: list, client: AsyncOpenAI) -> str:
    response = await client.chat.completions.create(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        messages=messages,
        temperature=0.7,
        top_p=0.8,
        max_tokens=2048,
    )
    return response.choices[0].message.content


# =============================================================================
# Prompt builders
# =============================================================================

def _build_findings_summary(record: dict) -> str:
    lines = []
    for f in record.get("findings", []):
        region  = f.get("anatomical_region", "unspecified").replace("_", " ")
        ftype   = f.get("finding_type", "").replace("_", " ")
        lat     = f.get("laterality", "not_specified")
        sev     = f.get("severity", "not_specified")
        conf    = f.get("confidence", "definite")
        primary = "PRIMARY" if f.get("is_primary") else "incidental"
        desc    = f.get("description", "")
        lines.append(f"  [{primary}] {ftype} in {region} ({lat}, {sev}, confidence={conf}) — \"{desc}\"")
    if not lines:
        lines.append("  No structured findings extracted.")
    impression = record.get("impression", {})
    lines.append(f"\nIMPRESSION: {impression.get('primary_diagnosis', '')}")
    secondary = impression.get("secondary_findings", [])
    if secondary:
        lines.append("Secondary: " + "; ".join(secondary))
    return "\n".join(lines)


def _positive_user_prompt(record: dict, condition: str, tier_id: int) -> str:
    tier      = TIERS[tier_id]
    summary   = _build_findings_summary(record)
    cond_desc = CONDITION_DESCRIPTIONS[condition]
    raw_f     = record.get("raw_findings", "")
    raw_i     = record.get("raw_impression", "")
    return (
        f"Study ID: {record['StudyID']}\n"
        f"Condition focus: {condition} — {cond_desc}\n\n"
        f"Structured Findings:\n{summary}\n\n"
        f"Raw Report:\nFINDINGS: {raw_f}\nIMPRESSION: {raw_i}\n\n"
        f"Task: Generate a Tier {tier_id} ({tier['name']}) VQA pair.\n"
        f"Instructions: {tier['description']}\n"
        f"This is a POSITIVE example — the study DOES contain {cond_desc}.\n"
        f"Answer format: {tier['answer_format']}\n\n"
        f"Output EXACTLY (no other text):\n"
        f"<QUESTION>your question here</QUESTION>\n"
        f"<ANSWER>your answer here</ANSWER>"
    )


def _negative_tier1_user_prompt(record: dict, absent_condition: str) -> str:
    cond_desc = CONDITION_DESCRIPTIONS[absent_condition]
    summary   = _build_findings_summary(record)
    return (
        f"Study ID: {record['StudyID']}\n"
        f"Condition focus: {absent_condition} — {cond_desc}\n\n"
        f"Structured Findings:\n{summary}\n\n"
        f"Raw Report:\nFINDINGS: {record.get('raw_findings','')}\nIMPRESSION: {record.get('raw_impression','')}\n\n"
        f"Task: Generate a Tier 1 (Binary Detection) VQA pair.\n"
        f"This is a NEGATIVE example — the study does NOT contain {cond_desc}.\n"
        f"Generate a Yes/No question asking about {cond_desc}. The correct answer is 'No'.\n"
        f"Answer format: Yes or No (one word only).\n\n"
        f"Output EXACTLY (no other text):\n"
        f"<QUESTION>your question here</QUESTION>\n"
        f"<ANSWER>No</ANSWER>"
    )


def _reviewer_prompt(original_prompt: str, question: str, answer: str, raw_findings: str, raw_impression: str) -> str:
    return (
        f"Review the following VQA pair for clinical accuracy and report grounding.\n\n"
        f"Original task: {original_prompt[:300]}...\n\n"
        f"Generated QA:\n<QUESTION>{question}</QUESTION>\n<ANSWER>{answer}</ANSWER>\n\n"
        f"Source report:\nFINDINGS: {raw_findings}\nIMPRESSION: {raw_impression}\n\n"
        f"If the QA is accurate and grounded in the report, respond EXACTLY:\n"
        f"<DECISION>APPROVED</DECISION>\n\n"
        f"If there is a problem, respond EXACTLY:\n"
        f"<DECISION>REVISION REQUIRED</DECISION>\n"
        f"<FEEDBACK>your feedback</FEEDBACK>"
    )


# =============================================================================
# QA extraction helper
# =============================================================================

def _extract_qa(text: str):
    q = re.findall(r"<QUESTION>\s*(.*?)\s*</QUESTION>", text, re.DOTALL)
    a = re.findall(r"<ANSWER>\s*(.*?)\s*</ANSWER>",    text, re.DOTALL)
    return (q[-1].strip() if q else ""), (a[-1].strip() if a else "")


# =============================================================================
# Core generation with reviewer loop
# =============================================================================

async def generate_qa(
    user_prompt: str,
    raw_findings: str,
    raw_impression: str,
    semaphore: asyncio.Semaphore,
    client: AsyncOpenAI,
    max_attempts: int = 5,
) -> dict | None:
    """Generator + reviewer loop (same pattern as make_QAs_batch.py)."""
    APPROVED = "<DECISION>APPROVED</DECISION>"
    async with semaphore:
        question, answer, feedback = "", "", None

        for attempt in range(1, max_attempts + 1):
            gen_content = user_prompt if feedback is None else (
                f"{user_prompt}\n\n"
                f"Previous attempt (rejected):\n"
                f"<QUESTION>{question}</QUESTION>\n<ANSWER>{answer}</ANSWER>\n"
                f"Reviewer feedback: {feedback}\n\nPlease revise."
            )

            gen_text = await call_llm(
                [{"role": "system", "content": SYSTEM_PROMPT_VQA_GENERATOR},
                 {"role": "user",   "content": gen_content}],
                client,
            )
            question, answer = _extract_qa(gen_text)

            if not question or not answer:
                feedback = "Missing <QUESTION> or <ANSWER> tags."
                continue

            rev_text = await call_llm(
                [{"role": "system", "content": SYSTEM_PROMPT_VQA_REVIEWER},
                 {"role": "user",   "content": _reviewer_prompt(
                     user_prompt, question, answer, raw_findings, raw_impression
                 )}],
                client,
            )

            fb_match = re.findall(r"<FEEDBACK>\s*(.*?)\s*</FEEDBACK>", rev_text, re.DOTALL)
            feedback = fb_match[-1].strip() if fb_match else None

            if APPROVED in rev_text:
                return {"question": question, "answer": answer, "num_attempts": attempt}

        logging.warning(f"QA not approved after {max_attempts} attempts — skipping.")
        return None


# =============================================================================
# Record processing
# =============================================================================

async def process_record(
    record: dict,
    tier_targets: dict,
    semaphore: asyncio.Semaphore,
    client: AsyncOpenAI,
) -> list:
    """Generate all VQA pairs for one study. Returns list of pipeline-format records."""
    conditions          = record.get("conditions", [])
    negative_conditions = record.get("negative_conditions", [])
    raw_f = record.get("raw_findings", "")
    raw_i = record.get("raw_impression", "")

    patient = record.get("patient_info", {})
    clinical_context = (
        f"Patient: {patient.get('age','?')}, {patient.get('sex','?')}. "
        f"Examination: {patient.get('examination','MRI BRAIN')}. "
        f"Indication: {patient.get('indication','')}\n\n"
        f"TECHNIQUE: {record.get('technique','')}\n\nFINDINGS: {raw_f}\n\nIMPRESSION: {raw_i}"
    )

    base = {
        "ID":            record["StudyID"],
        "3Dimage":       [],
        "conversations": [{"from": "human", "value": clinical_context.strip()}],
        "modality_map":  {},
    }

    outputs: list = []
    positive_conditions = [c for c in conditions if c not in ("NORMAL", "OTHER")]

    # Positive examples across all tiers
    for cond in positive_conditions:
        for tier_id, n_target in tier_targets.items():
            for _ in range(n_target):
                prompt = _positive_user_prompt(record, cond, tier_id)
                result = await generate_qa(prompt, raw_f, raw_i, semaphore, client)
                if result is None:
                    continue
                rec = dict(base)
                rec["QAs"] = [{
                    "Source Variable":    f"{cond}_tier{tier_id}",
                    "Question Type ID":   _QTYPE_FOR_TIER[tier_id],
                    "Question Type":      TIERS[tier_id]["name"],
                    "Question":           result["question"],
                    "Answer":             result["answer"],
                    "Answer Text":        result["answer"],
                    "Tier":               tier_id,
                    "Condition":          cond,
                    "Polarity":           "positive",
                    "Number of Attempts": result["num_attempts"],
                }]
                outputs.append(rec)

    # Tier-1 negative examples for absent conditions
    for absent_cond in negative_conditions:
        prompt = _negative_tier1_user_prompt(record, absent_cond)
        result = await generate_qa(prompt, raw_f, raw_i, semaphore, client)
        if result is None:
            continue
        rec = dict(base)
        rec["QAs"] = [{
            "Source Variable":    f"{absent_cond}_tier1_negative",
            "Question Type ID":   2,
            "Question Type":      TIERS[1]["name"],
            "Question":           result["question"],
            "Answer":             "No",
            "Answer Text":        "No",
            "Tier":               1,
            "Condition":          absent_cond,
            "Polarity":           "negative",
            "Number of Attempts": result["num_attempts"],
        }]
        outputs.append(rec)

    return outputs


# =============================================================================
# Checkpoint helpers
# =============================================================================

def _checkpoint_path(output_path: str) -> str:
    return output_path.replace(".json", ".checkpoint.json")


def _load_checkpoint(output_path: str) -> Tuple[set, list]:
    """Load done StudyIDs from checkpoint file and existing VQA records from output file."""
    ckpt = _checkpoint_path(output_path)
    done_ids: set = set()
    existing_records: list = []
    if os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            done_ids = set(json.load(f).get("done_ids", []))
        if done_ids and os.path.exists(output_path):
            with open(output_path, encoding="utf-8") as f:
                existing_records = json.load(f)
    return done_ids, existing_records


def _save_checkpoint(output_path: str, done_ids: set, all_records: list) -> None:
    """Write checkpoint log and update the output JSON with all VQA records so far."""
    with open(_checkpoint_path(output_path), "w", encoding="utf-8") as f:
        json.dump({"done_ids": sorted(done_ids)}, f, ensure_ascii=False)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)


# =============================================================================
# Main
# =============================================================================

async def main(args):
    with open(args.input, "r", encoding="utf-8") as f:
        records = json.load(f)

    valid  = [r for r in records if not r.get("parse_error") and r.get("findings")]
    normal = [r for r in records if r.get("conditions") == ["NORMAL"]]
    print(f"Loaded {len(records)} records. Valid: {len(valid)}, Normal: {len(normal)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Resume: skip studies already in the checkpoint
    done_ids, all_records = _load_checkpoint(args.output)
    if done_ids:
        n_total = len(valid)
        valid = [r for r in valid if str(r.get("StudyID", "")) not in done_ids]
        print(f"Resuming: {len(done_ids)}/{n_total} already done, {len(valid)} remaining.")
    else:
        print("No checkpoint found — starting fresh.")

    # Tier 1 gets 2 questions per condition to reach ~40% of total
    TIER_TARGETS = {1: 2, 2: 1, 3: 1, 4: 1}

    if valid:
        semaphore = asyncio.Semaphore(args.concurrency)
        client    = create_client()
        batch_buf: list = []

        async def _process(rec):
            return rec["StudyID"], await process_record(rec, TIER_TARGETS, semaphore, client)

        tasks = [_process(rec) for rec in valid]
        for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Generating VQA"):
            study_id, pairs = await coro
            done_ids.add(str(study_id))
            all_records.extend(pairs)
            batch_buf.extend(pairs)

            if len(batch_buf) >= 64:
                _save_checkpoint(args.output, done_ids, all_records)
                print(f"Checkpoint: {len(done_ids)} done.")
                batch_buf = []

        _save_checkpoint(args.output, done_ids, all_records)
        await client.close()
    else:
        print("Nothing left to process.")

    print(f"\nSaved {len(all_records)} VQA records → {args.output}")

    if all_records:
        cond_ctr  = Counter(r["QAs"][0]["Condition"] for r in all_records if r.get("QAs"))
        tier_ctr  = Counter(r["QAs"][0]["Tier"]      for r in all_records if r.get("QAs"))
        polar_ctr = Counter(r["QAs"][0]["Polarity"]  for r in all_records if r.get("QAs"))
        print("Condition distribution:", dict(cond_ctr))
        print("Tier distribution:     ", dict(tier_ctr))
        print("Polarity distribution: ", dict(polar_ctr))


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate multi-granularity VQA pairs (Step 3).")
    parser.add_argument("--input",       type=str, default="dataset/condition_assignments.json")
    parser.add_argument("--output",      type=str, default="dataset/vqa_pairs.json")
    parser.add_argument("--concurrency", type=int, default=64,
                        help="Max concurrent LLM calls.")
    args = parser.parse_args()

    time_now = datetime.now()
    log_dir  = os.path.join("logs", "generate_vqa", time_now.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, time_now.strftime("%H-%M-%S.log")),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    asyncio.run(main(args))
