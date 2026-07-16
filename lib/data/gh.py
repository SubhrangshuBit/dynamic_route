#!/usr/bin/env python
# coding=utf-8
"""
Gradient Health (GH) data pipeline.

Subcommands
-----------
parse
    Steps 1 & 2: Read a CSV of radiology reports, use a local vLLM endpoint to
    parse each report into a structured JSON schema, then assign one or more of
    the 11 target conditions (HEM, STR, SVD, TUM, MS, DEM, EPI, CVST, SEL, IH,
    ATR) using rule-based keyword matching.
    Output: condition_assignments.json + condition_stats.json

explode
    Step 3: Load the GH conversations+QAs JSON produced upstream, match each
    QA's report sentence to a canonical radiological finding via longest-first
    keyword matching, and write an exploded JSON (one record per QA).

Run:
    python lib/data/gh.py parse   --input dataset/reports.csv \\
                                   --output dataset/condition_assignments.json
    python lib/data/gh.py explode --input dataset/gh_conversations.json \\
                                   --output dataset/gh_exploded.json
"""

import os
import re
import sys
import json
import asyncio
import logging
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI, DefaultAioHttpClient

from lib.prompts import SYSTEM_PROMPT_REPORT_PARSER
from utils.io import load_config

# =============================================================================
# Ontologies — aligned with configs/datasets/gh.yaml + radiologyassistant.nl
# Brain MRI findings only (spine / peripheral excluded)
# =============================================================================

ANATOMICAL_REGIONS = [
    # Cerebral lobes
    "frontal_lobe",
    "parietal_lobe",
    "temporal_lobe",
    "occipital_lobe",
    "mesial_temporal_lobe",
    "parahippocampal_gyrus",
    # White matter compartments
    "periventricular_white_matter",
    "deep_white_matter",
    "subcortical_white_matter",
    # Deep grey matter
    "basal_ganglia",
    "thalamus",
    "internal_capsule",
    "putamen",
    "caudate",
    # Midline / commissural
    "corpus_callosum",
    "cingulate_gyrus",
    "insula",
    # Posterior fossa
    "cerebellum",
    "cerebellar_hemisphere",
    "brainstem",
    "pons",
    "midbrain",
    "medulla",
    # Limbic / memory
    "hippocampus",
    "amygdala",
    # Cortex / CSF spaces
    "cerebral_cortex",
    "subarachnoid_space",
    "ventricles",
    "choroid_plexus",
    # CPA / skull base
    "pontocerebellar_angle",
    # Sella / parasellar
    "sella_turcica",
    "pituitary_gland",
    "pituitary_stalk",
    "hypothalamus",
    "cavernous_sinus",
    "parasellar_region",
    # Venous sinuses
    "superior_sagittal_sinus",
    "transverse_sinus",
    "sigmoid_sinus",
    "straight_sinus",
    "cortical_vein",
    # Incidental / ancillary
    "paranasal_sinuses",
    "orbits",
    "mastoid",
    "not_specified",
]

FINDING_TYPES = [
    # ── Hemorrhage (HEM) ──────────────────────────────────────────────────────
    "hemorrhage",
    "intraparenchymal_hemorrhage",
    "intracerebral_hemorrhage",
    "subarachnoid_hemorrhage",
    "subdural_hematoma",
    "epidural_hematoma",
    "intraventricular_hemorrhage",
    "petechial_hemorrhage",
    "microhemorrhage",
    "chronic_microhemorrhage",
    "chronic_hemorrhage",
    "hemosiderin_deposition",
    "hemosiderin",
    "blood_products",
    "susceptibility_artifact",
    # ── Acute Stroke / Ischemia (STR) ─────────────────────────────────────────
    "acute_infarct",
    "acute_stroke",
    "territorial_infarct",
    "large_vessel_infarct",
    "mca_territory_infarct",
    "aca_territory_infarct",
    "pca_territory_infarct",
    "watershed_infarct",
    "cortical_infarct",
    "restricted_diffusion",
    "diffusion_restriction",
    # ── Small Vessel Disease / Chronic Ischemia (SVD) ─────────────────────────
    "infarct",
    "chronic_infarct",
    "lacunar_infarct",
    "cerebellar_infarct",
    "encephalomalacia",
    "white_matter_hyperintensity",
    "periventricular_hyperintensity",
    "deep_white_matter_hyperintensity",
    "subcortical_white_matter_hyperintensity",
    "small_vessel_disease",
    "microangiopathy",
    "chronic_small_vessel_disease",
    "microvascular_ischemic_change",
    "t2_hyperintensity",
    # ── Atrophy — general (ATR) ───────────────────────────────────────────────
    "atrophy",
    "cerebral_atrophy",
    "cortical_atrophy",
    "cerebellar_atrophy",
    "cerebral_volume_loss",
    "parenchymal_volume_loss",
    "gliosis",
    "volume_loss",
    "cortical_sulcal_prominence",
    # ── Dementia / Pattern-specific atrophy (DEM) ─────────────────────────────
    "hippocampal_volume_loss",
    "mesial_temporal_atrophy",
    "disproportionate_hippocampal_atrophy",
    "hippocampal_atrophy",
    "frontotemporal_atrophy",
    "posterior_cortical_atrophy",
    "parietal_atrophy",
    "temporal_atrophy",
    # ── Brain Tumors & Masses (TUM) ───────────────────────────────────────────
    "meningioma",
    "metastasis",
    "metastatic_disease",
    "glioma",
    "glioblastoma",
    "low_grade_glioma",
    "high_grade_glioma",
    "lymphoma",
    "hemangioblastoma",
    "ependymoma",
    "medulloblastoma",
    "enhancement",
    "enhancing_lesion",
    "ring_enhancing_lesion",
    "dural_enhancement",
    "dural_thickening",
    "mass_effect",
    "midline_shift",
    "cerebral_edema",
    "peritumoral_edema",
    # ── Multiple Sclerosis / Demyelination (MS) ───────────────────────────────
    "demyelination",
    "ms_lesion",
    "multiple_sclerosis",
    "ms",
    "juxtacortical_lesion",
    "infratentorial_lesion",
    "dawson_finger",
    "open_ring_enhancement",
    "tumefactive_demyelination",
    # ── Epilepsy — structural findings (EPI) ──────────────────────────────────
    "hippocampal_sclerosis",
    "mesial_temporal_sclerosis",
    "focal_cortical_dysplasia",
    "cortical_dysplasia",
    "cavernoma",
    "cavernous_malformation",
    "heterotopia",
    "cortical_tuber",
    "tuberous_sclerosis",
    "polymicrogyria",
    "pachygyria",
    "lissencephaly",
    "dual_pathology",
    # ── Cerebral Venous Sinus Thrombosis (CVST) ───────────────────────────────
    "dural_sinus_thrombosis",
    "cerebral_venous_thrombosis",
    "cortical_vein_thrombosis",
    "venous_infarct",
    "superior_sagittal_sinus_thrombosis",
    "transverse_sinus_thrombosis",
    # ── Sella / Parasellar Pathology (SEL) ────────────────────────────────────
    "pituitary_adenoma",
    "pituitary_macroadenoma",
    "pituitary_microadenoma",
    "craniopharyngioma",
    "rathke_cleft_cyst",
    "parasellar_mass",
    "cavernous_sinus_lesion",
    "pituitary_apoplexy",
    "empty_sella",
    # ── Intracranial Hypotension (IH) ─────────────────────────────────────────
    "intracranial_hypotension",
    "brain_sagging",
    "pachymeningeal_enhancement",
    "meningeal_enhancement_diffuse",
    "subdural_hygroma",
    "subdural_effusion",
    # ── Vascular / Other ──────────────────────────────────────────────────────
    "developmental_venous_anomaly",
    "aneurysm",
    "stenosis",
    "arteriovenous_malformation",
    "vasculitis",
    "perivascular_space",
    "arachnoid_cyst",
    "ventriculomegaly",
    "ventricular_enlargement",
    "hydrocephalus",
    "edema",
    "vasogenic_edema",
    "calcification",
    "artifact",
    "normal_variant",
    "other",
]


# =============================================================================
# Condition assignment (rule-based, no LLM)
# =============================================================================

ALL_CONDITIONS = ["HEM", "STR", "SVD", "TUM", "MS", "DEM", "EPI", "CVST", "SEL", "IH", "ATR"]

# Finding types that unambiguously signal each condition.
# "restricted_diffusion" / "diffusion_restriction" → STR (acute), not SVD.
# "infarct" (unqualified) → SVD (old/chronic); "acute_infarct" → STR.
CONDITION_KEYWORDS: Dict[str, List[str]] = {
    "HEM": [
        "hemorrhage",
        "intraparenchymal_hemorrhage",
        "intracerebral_hemorrhage",
        "lobar_hemorrhage",
        "subarachnoid_hemorrhage",
        "subdural_hematoma",
        "epidural_hematoma",
        "intraventricular_hemorrhage",
        "petechial_hemorrhage",
        "microhemorrhage",
        "microbleed",
        "chronic_microhemorrhage",
        "hemosiderin_deposition",
        "hemosiderin",
        "hemosiderin_rim",
        "cortical_superficial_siderosis",
        "blooming_artifact",
        "hemorrhagic_transformation",
        "hemorrhagic_infarct",
        "arteriovenous_malformation",
        "cavernoma",
        "cavernous_malformation",
    ],
    "STR": [
        "acute_infarct",
        "acute_stroke",
        "territorial_infarct",
        "mca_territory_infarct",
        "aca_territory_infarct",
        "pca_territory_infarct",
        "pica_territory_infarct",
        "cerebellar_infarct",
        "watershed_infarct",
        "border_zone_infarct",
        "cortical_infarct",
        "restricted_diffusion",
        "diffusion_restriction",
        "cytotoxic_edema",
        "dense_mca_sign",
    ],
    "SVD": [
        "chronic_infarct",
        "lacunar_infarct",
        "lacune",
        "encephalomalacia",
        "white_matter_hyperintensity",
        "white_matter_lesion",
        "periventricular_hyperintensity",
        "periventricular_lesion",
        "deep_white_matter_hyperintensity",
        "subcortical_white_matter_hyperintensity",
        "small_vessel_disease",
        "chronic_small_vessel_disease",
        "microvascular_ischemic_change",
        "leukoaraiosis",
        "dilated_perivascular_space",
        "fazekas",
    ],
    "TUM": [
        "meningioma",
        "metastasis",
        "metastatic_disease",
        "leptomeningeal_metastasis",
        "glioma",
        "glioblastoma",
        "oligodendroglioma",
        "astrocytoma",
        "low_grade_glioma",
        "high_grade_glioma",
        "lymphoma",
        "primary_cns_lymphoma",
        "hemangioblastoma",
        "ependymoma",
        "medulloblastoma",
        "enhancing_lesion",
        "ring_enhancing_lesion",
        "dural_tail",
        "mass_effect",
        "midline_shift",
        "peritumoral_edema",
        "obstructive_hydrocephalus",
    ],
    "MS": [
        "demyelination",
        "ms_lesion",
        "multiple_sclerosis",
        "periventricular_lesion",
        "juxtacortical_lesion",
        "infratentorial_lesion",
        "dawson_finger",
        "open_ring_enhancement",
        "tumefactive_demyelination",
        "black_hole",
        "gadolinium_enhancing_lesion",
        "adem",
        "acute_disseminated_encephalomyelitis",
        "neuromyelitis_optica",
        "nmosd",
    ],
    "DEM": [
        "hippocampal_volume_loss",
        "mesial_temporal_atrophy",
        "hippocampal_atrophy",
        "frontotemporal_atrophy",
        "posterior_cortical_atrophy",
        "parietal_atrophy",
        "precuneus_atrophy",
        "posterior_cingulate_atrophy",
        "knife_blade_atrophy",
        "midbrain_atrophy",
        "hummingbird_sign",
        "hot_cross_bun_sign",
        "mta_scale",
        "gca_scale",
        "fazekas",
        "strategic_infarction",
    ],
    "EPI": [
        "hippocampal_sclerosis",
        "mesial_temporal_sclerosis",
        "focal_cortical_dysplasia",
        "transmantle_sign",
        "heterotopia",
        "gray_matter_heterotopia",
        "subependymal_heterotopia",
        "cortical_tuber",
        "tuberous_sclerosis",
        "subependymal_nodule",
        "polymicrogyria",
        "pachygyria",
        "lissencephaly",
        "schizencephaly",
        "hemimegalencephaly",
        "ulegyria",
        "porencephaly",
        "ganglioglioma",
        "dysembryoplastic_neuroepithelial_tumor",
        "dnet",
        "hypothalamic_hamartoma",
        "sturge_weber",
        "cavernoma",
        "cavernous_malformation",
        "dual_pathology",
    ],
    "CVST": [
        "dural_sinus_thrombosis",
        "cerebral_venous_thrombosis",
        "cortical_vein_thrombosis",
        "deep_cerebral_venous_thrombosis",
        "venous_infarct",
        "hemorrhagic_venous_infarct",
        "superior_sagittal_sinus_thrombosis",
        "transverse_sinus_thrombosis",
        "straight_sinus_thrombosis",
        "sigmoid_sinus_thrombosis",
        "cavernous_sinus_thrombosis",
        "empty_delta_sign",
        "cord_sign",
        "bilateral_thalamic_infarct",
    ],
    "SEL": [
        "pituitary_adenoma",
        "pituitary_macroadenoma",
        "pituitary_microadenoma",
        "craniopharyngioma",
        "rathke_cleft_cyst",
        "suprasellar_mass",
        "parasellar_mass",
        "pituitary_stalk_thickening",
        "optic_chiasm_compression",
        "pituitary_apoplexy",
        "empty_sella",
        "germinoma",
        "cavernous_sinus_invasion",
    ],
    "IH": [
        "intracranial_hypotension",
        "spontaneous_intracranial_hypotension",
        "brain_sagging",
        "brainstem_sagging",
        "pachymeningeal_enhancement",
        "dural_thickening",
        "venous_engorgement",
        "subdural_hygroma",
        "subdural_effusion",
        "csf_leak",
        "low_lying_cerebellar_tonsils",
    ],
    "ATR": [
        "cerebral_atrophy",
        "cortical_atrophy",
        "cerebellar_atrophy",
        "global_cortical_atrophy",
        "cerebral_volume_loss",
        "parenchymal_volume_loss",
        "sulcal_widening",
        "cortical_sulcal_prominence",
        "ex_vacuo_dilatation",
        "ventricular_enlargement",
    ],
}

_FINDING_TO_CONDITIONS: Dict[str, Set[str]] = defaultdict(set)
for _cond, _kws in CONDITION_KEYWORDS.items():
    for _kw in _kws:
        _FINDING_TO_CONDITIONS[_kw].add(_cond)

_NORMAL_PHRASES = [
    "no significant abnormality",
    "no acute abnormality",
    "no acute intracranial abnormality",
    "unremarkable",
    "within normal limits",
    "no significant findings",
    "normal study",
    "normal mri",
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
    raw_text = " ".join(
        [
            str(record.get("raw_findings") or ""),
            str(record.get("raw_impression") or ""),
        ]
    ).lower()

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
# LLM client (shared by both subcommands)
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
# Parse subcommand — report parsing prompt (Step 1)
# =============================================================================

_REGION_LIST = "\n".join(f"  - {r}" for r in ANATOMICAL_REGIONS)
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
        technique=row.get("final_TECHNIQUE") or "Not specified",
        indication=row.get("final_INDICATION") or "Not specified",
        history=row.get("final_HISTORY") or "None",
        comparison=row.get("final_COMPARISON") or "None",
        findings=row.get("final_FINDINGS") or "",
        impression=row.get("final_IMPRESSION") or "",
        region_list=_REGION_LIST,
        finding_list=_FINDING_LIST,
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
# Parse subcommand — per-study parsing + condition assignment
# =============================================================================


async def parse_study(
    row: dict,
    semaphore: asyncio.Semaphore,
    client: AsyncOpenAI,
    max_attempts: int = 3,
) -> dict:
    """Parse one report row and assign conditions. Returns a structured record."""
    study_id = str(row.get("study_instance_uid", ""))
    async with semaphore:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_REPORT_PARSER},
            {"role": "user", "content": _build_user_prompt(row)},
        ]
        parsed = None
        for attempt in range(1, max_attempts + 1):
            try:
                text = await call_llm(messages, client)
                parsed = _extract_json(text)
                if parsed is not None:
                    break
                logging.warning(f"[{study_id}] attempt {attempt}: JSON parse failed, retrying")
            except Exception as e:
                logging.warning(f"[{study_id}] attempt {attempt}: LLM error: {e}")

        if parsed is None:
            logging.error(f"[{study_id}] all {max_attempts} attempts failed — returning empty")
            parsed = {
                "findings": [],
                "impression": {
                    "primary_diagnosis": "",
                    "secondary_findings": [],
                    "comparison_with_prior": None,
                    "is_normal": False,
                },
                "parse_error": True,
            }

        record = {
            "Study Instance ID": study_id,
            "patient_info": {
                "age": row.get("PatientAge") or "",
                "sex": row.get("PatientSex") or "",
                "size": row.get("PatientSize") or "",
                "weight": row.get("PatientWeight") or "",
                "indication": row.get("final_INDICATION", ""),
                "examination": row.get("final_EXAMINATION", ""),
                "technique": row.get("final_TECHNIQUE", ""),
            },
            "findings": parsed.get("findings", []),
            "impression": parsed.get("impression", {}),
            "raw_findings": row.get("final_FINDINGS") or "",
            "raw_impression": row.get("final_IMPRESSION") or "",
            "parse_error": parsed.get("parse_error", False),
        }

        conds = assign_conditions(record)
        record["conditions"] = conds
        record["negative_conditions"] = assign_negative_conditions(conds)
        return record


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

    if stats_path:
        os.makedirs(os.path.dirname(os.path.abspath(stats_path)), exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total": len(records),
                    "normal": normal_count,
                    "other": other_count,
                    "multilabel": multilabel,
                    "per_condition": dict(cond_counter),
                    "overlaps": dict(overlap_counter.most_common(20)),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Saved stats → {stats_path}")


# =============================================================================
# Checkpoint helpers (shared)
# =============================================================================


def _checkpoint_path(output_path: str) -> str:
    return output_path.replace(".json", ".checkpoint.json")


def _load_checkpoint(output_path: str) -> Tuple[set, list]:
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
    with open(_checkpoint_path(output_path), "w", encoding="utf-8") as f:
        json.dump({"done_ids": sorted(done_ids)}, f, ensure_ascii=False)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)


# =============================================================================
# Explode subcommand — finding matching + record explosion
# =============================================================================


def _load_finding_patterns(config_path: str = "configs/datasets/gh.yaml"):
    config = load_config(config_path)
    findings = [label for sublist in config.get("labels").values() for label in sublist]
    label_to_category: Dict[str, str] = {
        label: category for category, labels in config.get("labels").items() for label in labels
    }
    findings_sorted = sorted(set(findings), key=len, reverse=True)
    patterns: List[Tuple[str, "re.Pattern[str]"]] = [
        (f, re.compile(re.escape(f), re.IGNORECASE)) for f in findings_sorted
    ]
    return patterns, label_to_category


def match_finding(
    text: str,
    patterns: List[Tuple[str, "re.Pattern[str]"]],
) -> Tuple[Optional[str], List[str]]:
    """Longest-first case-insensitive keyword matching. Returns (best_match, all_matches)."""
    matches = [f for f, pat in patterns if pat.search(text)]
    if not matches:
        return None, []
    return matches[0], matches


def explode_record(
    rec: Dict,
    patterns: List[Tuple[str, "re.Pattern[str]"]],
    label_to_category: Dict[str, str],
) -> List[Dict]:
    """Explode a multi-QA GH record into one output record per QA with finding match."""
    base_id = rec.get("ID", "")
    images = rec.get("3Dimage", [])
    conversations = rec.get("conversations", [])
    modality_map = rec.get("modality_map", {})

    out: List[Dict] = []
    for qa in rec.get("QAs", []):
        report_sentence = qa.get("Report Sentence", "") or ""
        best_finding, all_matches = match_finding(report_sentence, patterns)

        if best_finding is None:
            continue

        qa_entry = {
            "Report Sentence": report_sentence,
            "Source Section": qa.get("Source Section", ""),
            "Finding": best_finding,
            "Finding Category": label_to_category.get(best_finding, "unknown"),
            "All Matched Findings": all_matches,
            "Question Type ID": qa.get("Question Type ID"),
            "Question Type": qa.get("Question Type", ""),
            "Question": qa.get("Question", ""),
            "Answer": qa.get("Answer", ""),
            "Number of Attempts": qa.get("Number of Attempts"),
        }
        out.append(
            {
                "ID": base_id,
                "3Dimage": images,
                "conversations": conversations,
                "modality_map": modality_map,
                "QAs": [qa_entry],
            }
        )
    return out


def print_explode_summary(records: List[Dict]) -> None:
    unique_ids = len({r["ID"] for r in records})
    total = len(records)
    finding_ctr: Counter = Counter()
    finding_category_ctr: Counter = Counter()
    qtype_ctr: Counter = Counter()
    answer_ctr: Counter = Counter()
    section_ctr: Counter = Counter()
    matched = unmatched = 0

    for rec in records:
        qa = rec["QAs"][0] if rec.get("QAs") else {}
        finding = qa.get("Finding")
        if finding:
            finding_ctr[finding] += 1
            finding_category_ctr[qa.get("Finding Category", "")] += 1
            matched += 1
        else:
            unmatched += 1
        qtype_ctr[qa.get("Question Type", "")] += 1
        answer_ctr[str(qa.get("Answer", ""))[:40]] += 1
        section_ctr[qa.get("Source Section", "")] += 1

    sep = "-" * 80
    print(sep)
    print(f"Unique IDs:        {unique_ids}")
    print(f"Total QA records:  {total}")
    print(f"Finding matched:   {matched} ({matched / total:.1%})")
    print(f"Finding unmatched: {unmatched} ({unmatched / total:.1%})")
    print(sep)
    print("\nFinding category distribution:")
    for k, v in finding_category_ctr.most_common():
        print(f"  {k:>40s}: {v}")
    print("\nQuestion Type distribution:")
    for k, v in qtype_ctr.most_common():
        print(f"  {k:>40s}: {v}")
    print("\nTop 20 matched findings:")
    for k, v in finding_ctr.most_common(20):
        print(f"  {k:>50s}: {v}")
    print(sep)


# =============================================================================
# Entry points
# =============================================================================


async def main_parse(args) -> None:
    df = pd.read_csv(args.input, low_memory=False)
    df = df[df["final_FINDINGS"].notna() | df["final_IMPRESSION"].notna()].reset_index(drop=True)
    rows = df.to_dict(orient="records")
    print(f"Loaded {len(rows)} studies from {args.input}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    done_ids, all_results = _load_checkpoint(args.output)
    if done_ids:
        n_total = len(rows)
        rows = [r for r in rows if str(r.get("study_instance_uid", "")) not in done_ids]
        print(f"Resuming: {len(done_ids)}/{n_total} already done, {len(rows)} remaining.")
    else:
        print("No checkpoint found — starting fresh.")

    if rows:
        semaphore = asyncio.Semaphore(args.concurrency)
        client = create_client()
        batch_buf: list = []

        tasks = [parse_study(row, semaphore, client) for row in rows]
        for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Parsing reports"):
            result = await coro
            all_results.append(result)
            done_ids.add(str(result.get("study_instance_uid", "")))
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


def main_explode(args) -> None:
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_exploded.json")

    patterns, label_to_category = _load_finding_patterns()
    findings_sorted = [f for f, _ in patterns]
    print(f"Finding patterns: {len(findings_sorted)} unique terms")

    with input_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    records: List[Dict] = []
    for rec in raw:
        records.extend(explode_record(rec, patterns, label_to_category))

    print_explode_summary(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {len(records)} records → {output_path}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = ArgumentParser(description="Gradient Health data pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # parse subcommand
    p = sub.add_parser("parse", help="Steps 1 & 2: parse reports + assign conditions.")
    p.add_argument("--input", required=True, help="Input CSV with FINDINGS / IMPRESSION columns.")
    p.add_argument("--output", default="dataset/condition_assignments.json")
    p.add_argument("--concurrency", type=int, default=32)

    # explode subcommand
    e = sub.add_parser("explode", help="Step 3: explode GH conversations+QAs JSON.")
    e.add_argument("--input", required=True, help="Path to raw GH conversations+QAs JSON.")
    e.add_argument("--output", default=None, help="Output path (default: <input_stem>_exploded.json).")

    args = parser.parse_args()

    time_now = datetime.now()
    log_dir = os.path.join("logs", f"gh_{args.cmd}", time_now.strftime("%Y-%m-%d"))
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, time_now.strftime("%H-%M-%S.log")),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.cmd == "parse":
        asyncio.run(main_parse(args))
    else:
        main_explode(args)
