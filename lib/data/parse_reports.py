#!/usr/bin/env python
# coding=utf-8
"""
Steps 1 & 2 — Structured Report Parsing + Condition Assignment.

Step 1: Reads a CSV of radiology reports and uses Qwen3-Next-80B (local vLLM
endpoint) to parse each report into a fixed structured schema.

Step 2: Maps each parsed study's finding_type entries to one or more of the
ten target conditions:
    HEM  - Intracranial Hemorrhage
    STR  - Acute Stroke / Brain Ischemia
    SVD  - Small Vessel Disease (chronic white matter / lacunar)
    TUM  - Brain Tumors & Masses
    MS   - Multiple Sclerosis / Demyelination
    DEM  - Dementia (pattern-specific atrophy)
    EPI  - Epilepsy (structural MRI findings)
    CVST - Cerebral Venous Sinus Thrombosis
    SEL  - Sella / Parasellar Pathology
    IH   - Intracranial Hypotension
    ATR  - General Cerebral Atrophy (non-specific)

A study can be multi-label. Studies with no matched condition get NORMAL or OTHER.

Conditions are grounded in the neuroradiology categories from
radiologyassistant.nl/neuroradiology (brain MRI studies only; spine excluded).
Finding types and condition keywords are aligned with configs/gh.yaml.

Output: condition_assignments.json (parsed records with "conditions" and
"negative_conditions" fields added), plus condition_stats.json.

Run:
    python lib/data/parse_reports.py \\
        --input  dataset/reports.csv \\
        --output dataset/condition_assignments.json \\
        --concurrency 32
"""

import os
import re
import sys
import json
import asyncio
import logging
from datetime import datetime
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient

sys.path.insert(0, str(Path(__file__).parent.parent))
from prompt_file import SYSTEM_PROMPT_REPORT_PARSER


# =============================================================================
# Fixed ontologies — aligned with configs/gh.yaml + radiologyassistant.nl
# Brain MRI findings only (spine / peripheral excluded)
# =============================================================================

ANATOMICAL_REGIONS = [
    # Cerebral lobes
    "frontal_lobe", "parietal_lobe", "temporal_lobe", "occipital_lobe",
    "mesial_temporal_lobe", "parahippocampal_gyrus",
    # White matter compartments
    "periventricular_white_matter", "deep_white_matter", "subcortical_white_matter",
    # Deep grey matter
    "basal_ganglia", "thalamus", "internal_capsule", "putamen", "caudate",
    # Midline / commissural
    "corpus_callosum", "cingulate_gyrus", "insula",
    # Posterior fossa
    "cerebellum", "cerebellar_hemisphere", "brainstem", "pons", "midbrain", "medulla",
    # Limbic / memory
    "hippocampus", "amygdala",
    # Cortex / CSF spaces
    "cerebral_cortex", "subarachnoid_space", "ventricles", "choroid_plexus",
    # CPA / skull base
    "pontocerebellar_angle",
    # Sella / parasellar
    "sella_turcica", "pituitary_gland", "pituitary_stalk", "hypothalamus",
    "cavernous_sinus", "parasellar_region",
    # Venous sinuses
    "superior_sagittal_sinus", "transverse_sinus", "sigmoid_sinus",
    "straight_sinus", "cortical_vein",
    # Incidental / ancillary
    "paranasal_sinuses", "orbits", "mastoid",
    "not_specified",
]

FINDING_TYPES = [
    # ── Hemorrhage (HEM) ──────────────────────────────────────────────────────
    "hemorrhage", "intraparenchymal_hemorrhage", "intracerebral_hemorrhage",
    "subarachnoid_hemorrhage", "subdural_hematoma", "epidural_hematoma",
    "intraventricular_hemorrhage", "petechial_hemorrhage",
    "microhemorrhage", "chronic_microhemorrhage", "chronic_hemorrhage",
    "hemosiderin_deposition", "hemosiderin", "blood_products",
    "susceptibility_artifact",

    # ── Acute Stroke / Ischemia (STR) ─────────────────────────────────────────
    "acute_infarct", "acute_stroke", "territorial_infarct",
    "large_vessel_infarct", "mca_territory_infarct", "aca_territory_infarct",
    "pca_territory_infarct", "watershed_infarct", "cortical_infarct",
    "restricted_diffusion", "diffusion_restriction",

    # ── Small Vessel Disease / Chronic Ischemia (SVD) ─────────────────────────
    "infarct", "chronic_infarct", "lacunar_infarct", "cerebellar_infarct",
    "encephalomalacia",
    "white_matter_hyperintensity", "periventricular_hyperintensity",
    "deep_white_matter_hyperintensity", "subcortical_white_matter_hyperintensity",
    "small_vessel_disease", "microangiopathy", "chronic_small_vessel_disease",
    "microvascular_ischemic_change", "t2_hyperintensity",

    # ── Atrophy — general (ATR) ───────────────────────────────────────────────
    "atrophy", "cerebral_atrophy", "cortical_atrophy", "cerebellar_atrophy",
    "cerebral_volume_loss", "parenchymal_volume_loss",
    "gliosis", "volume_loss", "cortical_sulcal_prominence",

    # ── Dementia / Pattern-specific atrophy (DEM) ─────────────────────────────
    "hippocampal_volume_loss", "mesial_temporal_atrophy",
    "disproportionate_hippocampal_atrophy", "hippocampal_atrophy",
    "frontotemporal_atrophy", "posterior_cortical_atrophy",
    "parietal_atrophy", "temporal_atrophy",

    # ── Brain Tumors & Masses (TUM) ───────────────────────────────────────────
    "meningioma", "metastasis", "metastatic_disease",
    "glioma", "glioblastoma", "low_grade_glioma", "high_grade_glioma",
    "lymphoma", "hemangioblastoma", "ependymoma", "medulloblastoma",
    "enhancement", "enhancing_lesion", "ring_enhancing_lesion",
    "dural_enhancement", "dural_thickening",
    "mass_effect", "midline_shift", "cerebral_edema", "peritumoral_edema",

    # ── Multiple Sclerosis / Demyelination (MS) ───────────────────────────────
    "demyelination", "ms_lesion", "multiple_sclerosis", "ms", 
    "juxtacortical_lesion", "infratentorial_lesion", "dawson_finger",
    "open_ring_enhancement", "tumefactive_demyelination",

    # ── Epilepsy — structural findings (EPI) ──────────────────────────────────
    "hippocampal_sclerosis", "mesial_temporal_sclerosis",
    "focal_cortical_dysplasia", "cortical_dysplasia",
    "cavernoma", "cavernous_malformation",
    "heterotopia", "cortical_tuber", "tuberous_sclerosis",
    "polymicrogyria", "pachygyria", "lissencephaly",
    "dual_pathology",

    # ── Cerebral Venous Sinus Thrombosis (CVST) ───────────────────────────────
    "dural_sinus_thrombosis", "cerebral_venous_thrombosis",
    "cortical_vein_thrombosis", "venous_infarct",
    "superior_sagittal_sinus_thrombosis", "transverse_sinus_thrombosis",

    # ── Sella / Parasellar Pathology (SEL) ────────────────────────────────────
    "pituitary_adenoma", "pituitary_macroadenoma", "pituitary_microadenoma",
    "craniopharyngioma", "rathke_cleft_cyst",
    "parasellar_mass", "cavernous_sinus_lesion",
    "pituitary_apoplexy", "empty_sella",

    # ── Intracranial Hypotension (IH) ─────────────────────────────────────────
    "intracranial_hypotension", "brain_sagging",
    "pachymeningeal_enhancement", "meningeal_enhancement_diffuse",
    "subdural_hygroma", "subdural_effusion",

    # ── Vascular / Other ──────────────────────────────────────────────────────
    "developmental_venous_anomaly", "aneurysm", "stenosis",
    "arteriovenous_malformation", "vasculitis",
    "perivascular_space", "arachnoid_cyst",
    "ventriculomegaly", "ventricular_enlargement", "hydrocephalus",
    "edema", "vasogenic_edema",
    "calcification", "artifact", "normal_variant", "other",
]


# =============================================================================
# Condition assignment (Step 2) — pure rule-based, no LLM
# =============================================================================

ALL_CONDITIONS = ["HEM", "STR", "SVD", "TUM", "MS", "DEM", "EPI", "CVST", "SEL", "IH", "ATR"]

# Each condition owns the finding_type tokens that unambiguously signal it.
# Note: "restricted_diffusion" / "diffusion_restriction" → STR (acute), not SVD.
# "infarct" (unqualified) → SVD (old/chronic); "acute_infarct" → STR.
CONDITION_KEYWORDS: Dict[str, List[str]] = {
    "HEM": [
        "hemorrhage", "intraparenchymal_hemorrhage", "intracerebral_hemorrhage",
        "subarachnoid_hemorrhage", "subdural_hematoma", "epidural_hematoma",
        "intraventricular_hemorrhage", "petechial_hemorrhage",
        "microhemorrhage", "chronic_microhemorrhage", "chronic_hemorrhage",
        "hemosiderin_deposition", "hemosiderin", "blood_products",
        "susceptibility_artifact",
    ],
    "STR": [
        "acute_infarct", "acute_stroke", "territorial_infarct",
        "large_vessel_infarct", "mca_territory_infarct", "aca_territory_infarct",
        "pca_territory_infarct", "watershed_infarct", "cortical_infarct",
        "restricted_diffusion", "diffusion_restriction",
    ],
    "SVD": [
        "infarct", "chronic_infarct", "lacunar_infarct", "cerebellar_infarct",
        "encephalomalacia",
        "white_matter_hyperintensity", "periventricular_hyperintensity",
        "deep_white_matter_hyperintensity", "subcortical_white_matter_hyperintensity",
        "small_vessel_disease", "microangiopathy", "chronic_small_vessel_disease",
        "microvascular_ischemic_change", "t2_hyperintensity",
    ],
    "TUM": [
        "meningioma", "metastasis", "metastatic_disease",
        "glioma", "glioblastoma", "low_grade_glioma", "high_grade_glioma",
        "lymphoma", "hemangioblastoma", "ependymoma", "medulloblastoma",
        "enhancement", "enhancing_lesion", "ring_enhancing_lesion",
        "dural_enhancement", "dural_thickening",
        "mass_effect", "midline_shift", "peritumoral_edema",
    ],
    "MS": [
        "demyelination", "ms_lesion", "multiple_sclerosis",
        "juxtacortical_lesion", "infratentorial_lesion", "dawson_finger",
        "open_ring_enhancement", "tumefactive_demyelination",
    ],
    "DEM": [
        "hippocampal_volume_loss", "mesial_temporal_atrophy",
        "disproportionate_hippocampal_atrophy", "hippocampal_atrophy",
        "frontotemporal_atrophy", "posterior_cortical_atrophy",
        "parietal_atrophy", "temporal_atrophy",
    ],
    "EPI": [
        "hippocampal_sclerosis", "mesial_temporal_sclerosis",
        "focal_cortical_dysplasia", "cortical_dysplasia",
        "cavernoma", "cavernous_malformation",
        "heterotopia", "cortical_tuber", "tuberous_sclerosis",
        "polymicrogyria", "pachygyria", "lissencephaly",
        "dual_pathology",
    ],
    "CVST": [
        "dural_sinus_thrombosis", "cerebral_venous_thrombosis",
        "cortical_vein_thrombosis", "venous_infarct",
        "superior_sagittal_sinus_thrombosis", "transverse_sinus_thrombosis",
    ],
    "SEL": [
        "pituitary_adenoma", "pituitary_macroadenoma", "pituitary_microadenoma",
        "craniopharyngioma", "rathke_cleft_cyst",
        "parasellar_mass", "cavernous_sinus_lesion",
        "pituitary_apoplexy", "empty_sella",
    ],
    "IH": [
        "intracranial_hypotension", "brain_sagging",
        "pachymeningeal_enhancement", "meningeal_enhancement_diffuse",
        "subdural_hygroma", "subdural_effusion",
    ],
    "ATR": [
        "atrophy", "cerebral_atrophy", "cortical_atrophy", "cerebellar_atrophy",
        "cerebral_volume_loss", "parenchymal_volume_loss",
        "gliosis", "volume_loss", "cortical_sulcal_prominence",
    ],
}

_FINDING_TO_CONDITIONS: Dict[str, Set[str]] = defaultdict(set)
for _cond, _kws in CONDITION_KEYWORDS.items():
    for _kw in _kws:
        _FINDING_TO_CONDITIONS[_kw].add(_cond)

_NORMAL_PHRASES = [
    "no significant abnormality", "no acute abnormality",
    "no acute intracranial abnormality", "unremarkable",
    "within normal limits", "no significant findings",
    "normal study", "normal mri",
]


def assign_conditions(record: dict) -> List[str]:
    """Return condition labels (e.g. ['HEM', 'STR']) for one parsed study."""
    conditions: Set[str] = set()
    for finding in record.get("findings", []):
        ftype = (finding.get("finding_type") or "").lower().strip()
        conditions.update(_FINDING_TO_CONDITIONS.get(ftype, set()))

    if conditions:
        return sorted(conditions)

    # Fallback: scan raw text
    impression_obj = record.get("impression", {})
    raw_text = " ".join([
        str(record.get("raw_findings") or ""),
        str(record.get("raw_impression") or ""),
    ]).lower()

    if impression_obj.get("is_normal") or any(p in raw_text for p in _NORMAL_PHRASES):
        return ["NORMAL"]

    for cond, keywords in CONDITION_KEYWORDS.items():
        for kw in keywords:
            if kw.replace("_", " ") in raw_text or kw in raw_text:
                conditions.add(cond)

    return sorted(conditions) if conditions else ["OTHER"]


def assign_negative_conditions(conditions: List[str]) -> List[str]:
    """Return conditions this study is explicitly negative for."""
    return sorted(set(ALL_CONDITIONS) - set(conditions))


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
        temperature=0.1,
        top_p=0.9,
        max_tokens=4096,
    )
    return response.choices[0].message.content


# =============================================================================
# Parsing prompt (Step 1)
# =============================================================================

_REGION_LIST  = "\n".join(f"  - {r}" for r in ANATOMICAL_REGIONS)
_FINDING_LIST = "\n".join(f"  - {f}" for f in FINDING_TYPES)

_USER_TEMPLATE = """\
Parse the following MRI brain radiology report into structured JSON.

REPORT:
TECHNIQUE: {technique}
INDICATION: {indication}
HISTORY: {history}
COMPARISON: {comparison}
FINDINGS:
{findings}
IMPRESSION:
{impression}

Return ONLY valid JSON matching this schema exactly — no markdown, no extra text:
{{
  "findings": [
    {{
      "anatomical_region": "<one of the allowed regions>",
      "finding_type": "<one of the allowed types>",
      "laterality": "<left|right|bilateral|midline|not_specified>",
      "severity": "<mild|moderate|severe|<quantitative string>|not_specified>",
      "confidence": "<definite|probable|possible|cannot_exclude>",
      "is_primary": <true|false>,
      "description": "<brief verbatim phrase from report>"
    }}
  ],
  "impression": {{
    "primary_diagnosis": "<concise primary diagnosis>",
    "secondary_findings": ["<finding 1>", "..."],
    "comparison_with_prior": "<summary or null if no prior>",
    "is_normal": <true if report states no significant abnormality, else false>
  }}
}}

Allowed anatomical_region values:
{region_list}

Allowed finding_type values:
{finding_list}

Rules:
1. Include only findings explicitly stated in the report.
2. If the report says "no evidence of X", do NOT create a finding entry for X.
3. Normal/unremarkable structures should not appear as findings.
4. is_primary=true for the main diagnosis; false for incidental findings.
5. Use the closest ontology term; use "other" only if no term fits.
6. For acute stroke findings (DWI restriction, acute infarct), use STR-specific
   terms such as "acute_infarct", "restricted_diffusion", "territorial_infarct".
7. Distinguish chronic lacunar / white-matter findings (→ SVD terms) from acute
   DWI-positive infarcts (→ STR terms).
"""


def _build_user_prompt(row: dict) -> str:
    return _USER_TEMPLATE.format(
        technique    = row.get("final_TECHNIQUE") or "Not specified",
        indication   = row.get("final_INDICATION") or "Not specified",
        history      = row.get("final_HISTORY") or "None",
        comparison   = row.get("final_COMPARISON") or "None",
        findings     = row.get("final_FINDINGS") or "",
        impression   = row.get("final_IMPRESSION") or "",
        region_list  = _REGION_LIST,
        finding_list = _FINDING_LIST,
    )


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]+\}", text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                return None
    return None


# =============================================================================
# Per-study parsing + assignment
# =============================================================================

async def parse_study(
    row: dict,
    semaphore: asyncio.Semaphore,
    client: AsyncOpenAI,
    max_attempts: int = 3,
) -> dict:
    """Parse one report row and assign conditions. Returns a structured record."""
    study_id = str(row.get("StudyID", ""))
    async with semaphore:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_REPORT_PARSER},
            {"role": "user",   "content": _build_user_prompt(row)},
        ]
        parsed = None
        for attempt in range(1, max_attempts + 1):
            try:
                text   = await call_llm(messages, client)
                parsed = _extract_json(text)
                if parsed is not None:
                    break
                logging.warning(f"[{study_id}] attempt {attempt}: JSON parse failed, retrying")
            except Exception as e:
                logging.warning(f"[{study_id}] attempt {attempt}: LLM error: {e}")

        if parsed is None:
            logging.error(f"[{study_id}] all {max_attempts} attempts failed — returning empty")
            parsed = {
                "findings":  [],
                "impression": {"primary_diagnosis": "", "secondary_findings": [],
                               "comparison_with_prior": None, "is_normal": False},
                "parse_error": True,
            }

        record = {
            "StudyID": study_id,
            "patient_info": {
                "age":         row.get("PatientAge") or '',
                "sex":         row.get("PatientSex") or '',
                "size":        row.get("PatientSize") or '',
                "weight":      row.get("PatientWeight") or '',
                "indication":  row.get("final_INDICATION", ''),
                "examination": row.get("final_EXAMINATION", ''),
                "technique":   row.get("final_TECHNIQUE", ''),
            },
            "findings":       parsed.get("findings", []),
            "impression":     parsed.get("impression", {}),
            "raw_findings":   row.get("final_FINDINGS") or "",
            "raw_impression": row.get("final_IMPRESSION") or "",
            "parse_error":    parsed.get("parse_error", False),
        }

        # Step 2: assign conditions inline (no extra LLM call)
        conds = assign_conditions(record)
        record["conditions"]          = conds
        record["negative_conditions"] = assign_negative_conditions(conds)
        return record


# =============================================================================
# Distribution report
# =============================================================================

def print_distribution(records: list, stats_path: str) -> None:
    cond_counter: Counter = Counter()
    multilabel = normal_count = other_count = 0
    overlap_counter: Counter = Counter()

    for rec in records:
        conds = rec.get("conditions", [])
        if conds == ["NORMAL"]:
            normal_count += 1
        elif conds == ["OTHER"]:
            other_count += 1
        else:
            for c in conds:
                cond_counter[c] += 1
            if len(conds) > 1:
                multilabel += 1
                overlap_counter["+".join(sorted(conds))] += 1

    sep = "-" * 70
    print(sep)
    print(f"Total studies:  {len(records)}")
    print(f"Normal:         {normal_count}")
    print(f"Other:          {other_count}")
    print(f"Multi-label:    {multilabel}")
    print(sep)
    for cond in ALL_CONDITIONS:
        print(f"  {cond}: {cond_counter.get(cond, 0)}")
    print("\nTop multi-label overlaps:")
    for combo, cnt in overlap_counter.most_common(10):
        print(f"  {combo}: {cnt}")
    print(sep)

    os.makedirs(os.path.dirname(os.path.abspath(stats_path)), exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({
            "total": len(records), "normal": normal_count, "other": other_count,
            "multilabel": multilabel, "per_condition": dict(cond_counter),
            "overlaps": dict(overlap_counter.most_common(20)),
        }, f, ensure_ascii=False, indent=2)
    print(f"Saved stats → {stats_path}")


# =============================================================================
# Checkpoint helpers
# =============================================================================

def _checkpoint_path(output_path: str) -> str:
    return output_path.replace(".json", ".checkpoint.json")


def _load_checkpoint(output_path: str) -> Tuple[set, list]:
    """Load done IDs from checkpoint file and existing records from output file."""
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
    """Write checkpoint log and update the output JSON with all records so far."""
    with open(_checkpoint_path(output_path), "w", encoding="utf-8") as f:
        json.dump({"done_ids": sorted(done_ids)}, f, ensure_ascii=False)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)


# =============================================================================
# Main
# =============================================================================

async def main(args):
    df = pd.read_csv(args.input, low_memory=False)
    df = df[df["final_FINDINGS"].notna() | df["final_IMPRESSION"].notna()].reset_index(drop=True)
    rows = df.to_dict(orient="records")
    print(f"Loaded {len(rows)} studies from {args.input}")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    # Resume: skip studies already in the checkpoint
    done_ids, all_results = _load_checkpoint(args.output)
    if done_ids:
        n_total = len(rows)
        rows = [r for r in rows if str(r.get("StudyID", "")) not in done_ids]
        print(f"Resuming: {len(done_ids)}/{n_total} already done, {len(rows)} remaining.")
    else:
        print("No checkpoint found — starting fresh.")

    if not rows:
        print("Nothing left to process.")
    else:
        semaphore = asyncio.Semaphore(args.concurrency)
        client    = create_client()
        batch_buf: list = []

        tasks = [parse_study(row, semaphore, client) for row in rows]
        for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Parsing reports"):
            result = await coro
            all_results.append(result)
            done_ids.add(str(result.get("StudyID", "")))
            batch_buf.append(result)

            if len(batch_buf) >= 128:
                _save_checkpoint(args.output, done_ids, all_results)
                print(f"Checkpoint: {len(done_ids)} done.")
                batch_buf = []

        _save_checkpoint(args.output, done_ids, all_results)
        await client.close()

    print(f"\nSaved {len(all_results)} records → {args.output}")

    errors = sum(1 for r in all_results if r.get("parse_error"))
    print(f"Parse errors: {errors} / {len(all_results)}")
    print_distribution(all_results, args.output.replace(".json", "_stats.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description="Parse reports + assign conditions (Steps 1 & 2).")
    parser.add_argument("--input",       type=str, required=True,
                        help="Input CSV with FINDINGS / IMPRESSION columns.")
    parser.add_argument("--output",      type=str, default="dataset/condition_assignments.json",
                        help="Output JSON (includes conditions + negative_conditions).")
    parser.add_argument("--concurrency", type=int, default=32,
                        help="Max concurrent LLM calls.")
    args = parser.parse_args()

    time_now = datetime.now()
    log_dir  = os.path.join("logs", "parse_reports_GH", time_now.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, time_now.strftime("%H-%M-%S.log")),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    asyncio.run(main(args))
