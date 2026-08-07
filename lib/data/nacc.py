#!/usr/bin/env python
# coding=utf-8
"""
NACC data pipeline.

Subcommands
-----------
mcq
    Generate multiple-choice QA pairs from NACC imaging evidence variables.
    Output: dataset/naccqa/nacc_mcq_pairs_<index>.csv

convo
    Convert NACC MCQ CSV into the canonical pipeline conversation JSON format
    consumed by RadiologyDataset.
    Output: dataset/naccqa/NACC_conversationsQAs_exploded.json

Run:
    python lib/data/nacc.py mcq   --output dataset/naccqa/nacc_mcq_pairs_0.csv
    python lib/data/nacc.py convo --input  dataset/naccqa/nacc_mcq_pairs_0.csv \\
                                   --output dataset/naccqa/NACC_conversationsQAs_exploded.json
"""

import re
import os
import ast
import json
import random
import yaml
import pandas as pd

from tqdm import tqdm
from pathlib import Path
from typing import Any, Dict, List

# =============================================================================
# NACC variable definitions and value mappings
# =============================================================================

NACC_VARIABLE_DEFINITIONS = {
    "CVDIMAG1": "Single strategic infarct",
    "CVDIMAG2": "Multiple infarcts",
    "IMAGLAC": "Lacunar infarct(s)",
    "INFNETW": "Cystic infarction in cognitive network(s)",
    "HIPPATR": "Hippocampal atrophy",
    "MRFTLD": "Frontal or anterior temporal atrophy for frontotemporal lobar degeneration",
    "IMAGMACH": "Macrohemorrhage(s)",
    "IMAGMICH": "Microhemorrhage(s)",
    "IMAGEWMH": "Extensive white-matter hyperintensity",
    "INFWMH": "Combined infarction, extensive white-matter hyperintensity, and executive impairment",
    "STKIMAG": "Stroke confirmed by neuroimaging",
}

NACC_CONTEXT_MAPPINGS = {
    "SEX": {
        "1": "Male",
        "2": "Female",
    },
    "RACE": {
        "1": "White",
        "2": "Black or African American",
        "3": "American Indian or Alaska Native",
        "4": "Native Hawaiian or Other Pacific Islander",
        "5": "Asian",
        "50": "Other (specify)",
        "99": "Unknown",
    },
}

NACC_VALUE_MAPPINGS = {
    "CVDIMAG1": {
        "0": "No",
        "1": "Yes",
        "8": "Not applicable",
        "-4": "Not available",
    },
    "CVDIMAG2": {
        "0": "No",
        "1": "Yes",
        "8": "Not applicable",
        "-4": "Not available",
    },
    "HIPPATR": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
    "IMAGLAC": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
    "IMAGMACH": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
    "IMAGMICH": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
    "IMAGEWMH": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
    "INFNETW": {
        "0": "No",
        "1": "Yes",
        "9": "Unknown, no imaging data",
        "-4": "Not available",
    },
    "INFWMH": {
        "0": "No",
        "1": "Yes",
        "9": "Unknown, no imaging data",
        "-4": "Not available",
    },
    "STKIMAG": {
        "0": "No",
        "1": "Yes",
        "8": "Subject did not have a previous symptomatic stroke",
        "9": "Unknown, no relevant imaging data available",
        "-4": "Not available",
    },
    "MRFTLD": {
        "0": "No",
        "1": "Yes",
        "8": "Unknown/not assessed",
        "-4": "Not available",
    },
}


# =============================================================================
# MCQ subcommand — question templates
# =============================================================================


def _question_templates() -> Dict[str, List[str]]:
    return {
        "CVDIMAG1": [
            "Is there evidence of a single strategic infarct on MR imaging?",
            "Does MR imaging show the presence of a single strategic infarct?",
            "Is a single strategic infarct present in the provided scan(s)?",
            "Are there signs of a single strategic infarct on the scan(s)?",
            "Can a single strategic infarct be identified on the imaging?",
        ],
        "CVDIMAG2": [
            "Is there evidence of multiple infarcts on MR imaging?",
            "Does the imaging show the presence of multiple infarcts?",
            "Are multiple infarcts present in the provided scan(s)?",
            "Does the provided scan(s) reveal multiple infarcts?",
            "Can multiple infarcts be detected on the imaging?",
        ],
        "HIPPATR": [
            "Is there evidence of hippocampal atrophy on MR imaging?",
            "Does the imaging show hippocampal atrophy?",
            "Is hippocampal atrophy visible on imaging?",
            "Are there signs of hippocampal atrophy on the provided scan(s)?",
            "Does the hippocampus appear atrophied on MRI?",
        ],
        "IMAGLAC": [
            "Are there lacunar infarcts visible on MR imaging?",
            "Does the imaging show evidence of lacunar infarcts?",
            "Are lacunar infarcts present in the imaging?",
            "Does the scan(s) reveal lacunar infarcts?",
            "Is there evidence of small vessel disease with lacunar infarcts?",
        ],
        "IMAGMACH": [
            "Are there macrohemorrhages visible on MR imaging?",
            "Does the imaging show evidence of macrohemorrhages?",
            "Are macrohemorrhages present in the imaging?",
            "Does the scan(s) reveal macrohemorrhages?",
            "Is there evidence of large hemorrhages on MRI?",
        ],
        "IMAGMICH": [
            "Are there microhemorrhages visible on MR imaging?",
            "Does the imaging show evidence of microhemorrhages?",
            "Are microhemorrhages present in the imaging?",
            "Does the scan(s) reveal microhemorrhages?",
            "Is there evidence of small hemorrhages on MRI?",
        ],
        "IMAGEWMH": [
            "Is there extensive white matter hyperintensity on the imaging?",
            "Does the imaging show extensive white matter hyperintensity?",
            "Are there extensive white matter hyperintensities visible?",
            "Does the scan(s) reveal extensive white matter hyperintensity?",
            "Is there evidence of extensive white matter hyperintensities on the imaging?",
        ],
        "INFNETW": [
            "Is there evidence of cystic infarction(s) in cognitive networks on the imaging?",
            "Does the MR imaging show cystic infarction(s) in cognitive networks?",
            "Are there cystic infarction(s) in cognitive networks visible on the imaging?",
            "Does the scan(s) reveal cystic infarction(s) in cognitive networks?",
            "Is there evidence of cystic infarction(s) in cognitive networks on MRI?",
        ],
        "INFWMH": [
            "Is there evidence of combined infarction, extensive WMH, and executive impairment on the imaging?",
            "Does MRI show combined infarction, extensive WMH, and executive impairment?",
            "Are there signs of combined infarction, extensive WMH, and executive impairment?",
            "Does the scan(s) reveal combined infarction, extensive WMH, and executive impairment?",
            "Is there evidence of the combined infarction, extensive WMH, and executive impairment on MRI?",
        ],
        "STKIMAG": [
            "Is stroke confirmed by neuroimaging?",
            "Does the imaging confirm the presence of a stroke?",
            "Is there neuroimaging evidence of stroke?",
            "Does the scan(s) confirm a stroke?",
            "Are there signs of stroke visible on MRI?",
        ],
        "MRFTLD": [
            "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
            "Does the imaging show frontal or anterior temporal atrophy (FTLD)?",
            "Is there evidence of frontal or anterior temporal atrophy on the imaging?",
            "Does the scan(s) reveal frontal or anterior temporal atrophy?",
            "Are there signs of atrophy in the frontal or anterior temporal lobes on MRI?",
        ],
    }


def _create_mcq_template(
    question: str, finding_name: str, value: str
) -> Dict[str, Any]:
    """Create a single MCQ template for a given question, finding name, and value."""
    options = {"A": "Yes", "B": "No"}
    if value == "0":
        correct_answer = "B"
        explanation = "No"
    elif value == "1":
        correct_answer = "A"
        explanation = "Yes"
    else:
        raise ValueError(f"Unsupported value: {value}")
    return {
        "question": question,
        "options": options,
        "correct_answer": correct_answer,
        "explanation": explanation,
    }


def generate_mcq_templates(
    question_index: int = 0,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Generate MCQ templates for values 0/1 of each imaging finding variable."""
    templates_src = _question_templates()
    variable_configs = {
        var: {
            "question": templates_src[var][
                question_index % len(templates_src[var])
            ],
            "finding_name": NACC_VARIABLE_DEFINITIONS[var].lower(),
        }
        for var in NACC_VARIABLE_DEFINITIONS
    }
    templates: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for var, cfg in variable_configs.items():
        templates[var] = {
            value: _create_mcq_template(
                cfg["question"], cfg["finding_name"], value
            )
            for value in ["0", "1"]
        }
    return templates


def generate_mcq_pairs_for_row(
    row: pd.Series,
    imagev_cols: List[str],
    mcq_templates: Dict[str, Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Generate MCQ pairs for a single row of NACC data."""
    qa_pairs = []
    for col in imagev_cols:
        if col not in row or pd.isna(row[col]):
            continue
        value = str(int(row[col])) if not pd.isna(row[col]) else "-4"
        if value == "-4":
            continue
        if value == "8" and col != "STKIMAG":
            continue
        if value not in NACC_VALUE_MAPPINGS.get(col, {}):
            continue
        if col not in mcq_templates or value not in mcq_templates[col]:
            continue

        mcq_data = mcq_templates[col][value]
        options_text = "\n".join(
            f"({opt}) {text}" for opt, text in mcq_data["options"].items()
        )

        qa_pairs.append(
            {
                "question": mcq_data["question"],
                "options": options_text,
                "correct_answer": mcq_data["correct_answer"],
                "explanation": mcq_data["explanation"],
                "variable": col,
                "variable_definition": NACC_VARIABLE_DEFINITIONS[col],
                "value": value,
                "value_meaning": NACC_VALUE_MAPPINGS[col][value],
                "naccid": row.get("NACCID", ""),
                "context": {
                    "age": row.get("NACCAGE", ""),
                    "sex": NACC_CONTEXT_MAPPINGS["SEX"][
                        str(row.get("SEX", ""))
                    ],
                    "education": row.get("EDUC", ""),
                    "race": NACC_CONTEXT_MAPPINGS["RACE"][
                        str(row.get("RACE", ""))
                    ],
                },
                "image": row.get("filenames", ""),
            }
        )
    return qa_pairs


def generate_qa_dataset(
    df: pd.DataFrame,
    imagev_cols: List[str],
    max_pairs_per_variable: int = 3,
    question_index: int = 0,
) -> pd.DataFrame:
    """Generate a complete MCQ dataset from the NACC dataframe."""
    mcq_templates = generate_mcq_templates(question_index)
    all_qa_pairs = []

    for _, row in df.iterrows():
        if row.get("filenames", "") == "{}":
            continue
        qa_pairs = generate_mcq_pairs_for_row(row, imagev_cols, mcq_templates)
        random.shuffle(qa_pairs)

        variable_counts: Dict[str, int] = {}
        filtered = []
        for pair in qa_pairs:
            var = pair["variable"]
            if variable_counts.get(var, 0) < max_pairs_per_variable:
                filtered.append(pair)
                variable_counts[var] = variable_counts.get(var, 0) + 1
        all_qa_pairs.extend(filtered)

    qa_df = pd.DataFrame(all_qa_pairs)
    if not qa_df.empty:
        qa_df["dataset"] = "NACC"
        qa_df["source"] = "imaging_evidence"
        qa_df["generated_at"] = pd.Timestamp.now()
        column_order = [
            "question",
            "options",
            "correct_answer",
            "explanation",
            "variable",
            "variable_definition",
            "value",
            "value_meaning",
            "naccid",
            "context",
            "image",
            "dataset",
            "source",
            "generated_at",
        ]
        qa_df = qa_df[column_order]
    return qa_df


# =============================================================================
# Convo subcommand — CSV → conversation JSON
# =============================================================================

CANONICAL_MODALITIES = {
    "T1",
    "T1CE",
    "T2",
    "FLAIR",
    "DWI",
    "ADC",
    "SWI",
    "T2_STAR",
    "MRA",
    "MRV",
    "PD",
    "DTI",
    "DCE_PITUITARY",
    "FIELDMAP",
    "LOCALIZER",
    "REFORMAT",
    "OTHER",
    "UNKNOWN_DIAGNOSTIC",
}


def _s(x, dash="N/A"):
    """Stringify while handling NaN/None cleanly."""
    if pd.isna(x):
        return dash
    return str(x).strip()


def infer_modality_from_path(p: str) -> str:
    modality = p.split("/")[-3]
    return (
        modality if modality in CANONICAL_MODALITIES else "UNKNOWN_DIAGNOSTIC"
    )


def parse_image_modalities(cell, filepath: str) -> tuple:
    """
    Accept several shapes of image/modality input and return (paths_list, modality_map).

    Handles: dict {path: modality} or {modality: [paths]}, list of dicts,
    list of paths, JSON/Python-literal strings, and delimited path strings.
    """
    obj = cell
    if isinstance(cell, str):
        s = cell.strip()
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            try:
                obj = ast.literal_eval(s)
            except Exception:
                obj = [p.strip() for p in re.split(r";|,", s) if p.strip()]

    paths, modality_map = [], {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (list, tuple, set)) or (
                isinstance(v, dict)
                and any(key in v for key in ("paths", "files"))
            ):
                seq = (
                    (v.get("paths") or v.get("files") or [])
                    if isinstance(v, dict)
                    else v
                )
                for p in seq:
                    p = str(p).strip()
                    if not p:
                        continue
                    abspath = os.path.join(filepath, p)
                    paths.append(abspath)
                    modality_map[abspath] = infer_modality_from_path(abspath)
            else:
                p = str(k).strip()
                if p:
                    paths.append(p)
                    modality_map[p] = _s(v, dash=infer_modality_from_path(p))
        return paths, modality_map

    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                p = (
                    item.get("path")
                    or item.get("p")
                    or item.get("file")
                    or item.get("f")
                )
                m = (
                    item.get("modality")
                    or item.get("m")
                    or item.get("type")
                    or item.get("t")
                )
                if p:
                    p = str(p).strip()
                    paths.append(p)
                    modality_map[p] = _s(m, dash=infer_modality_from_path(p))
            else:
                p = str(item).strip()
                if p:
                    paths.append(p)
                    modality_map[p] = infer_modality_from_path(p)
        return paths, modality_map

    if isinstance(obj, str) and obj:
        p = obj.strip()
        return [p], {p: infer_modality_from_path(p)}

    return [], {}


def build_clinical_context_nacc(row: pd.Series) -> str:
    ctx = eval(row.get("context"))
    age = _s(ctx.get("age"))
    race = _s(ctx.get("race", "").lower())
    sex = _s(ctx.get("sex", "").lower())
    educ = _s(ctx.get("education"))
    return (
        "Clinical context:"
        f"{age} years old {race} {sex} with {educ} years of education."
    )


def build_gpt_ground_truth(row: pd.Series, cols: List[str] = None) -> str:
    if cols:
        return "\n\n".join(f"{col}: {_s(row.get(col))}" for col in cols)
    return ""


def df_to_conversation_nacc(
    df: pd.DataFrame, out_path: str, gpt_cols: List[str] = None
) -> str:
    """Convert NACC MCQ DataFrame to pipeline-format conversation JSON."""
    records = []
    for _, row in tqdm(
        df.iterrows(), total=len(df), desc="Processing NACC rows"
    ):
        image_files = []
        imaging_evidence = ast.literal_eval(row["image"])
        for key, value in imaging_evidence.items():
            if isinstance(value, list):
                image_files.extend(value)
            else:
                image_files.append(value)

        images, modality_map = parse_image_modalities(image_files, filepath="")

        human = {"from": "human", "value": build_clinical_context_nacc(row)}
        gpt = {
            "from": "gpt",
            "value": build_gpt_ground_truth(row, cols=gpt_cols),
        }

        qas = {
            "Source Variable": row.get("variable", ""),
            "Variable Definition": row.get("variable_definition", ""),
            "Question Type ID": row.get("question_type_id", 0),
            "Question Type": row.get("question_type", ""),
            "Question": row.get("question", "")
            + "\n"
            + row.get("options", ""),
            "Answer": row.get("correct_answer", ""),
            "Answer Text": row.get("explanation", ""),
        }

        records.append(
            {
                "ID": str(row["naccid"]),
                "3Dimage": images,
                "conversations": [human, gpt],
                "modality_map": modality_map,
                "QAs": [qas],
            }
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return out_path


# =============================================================================
# Entry points
# =============================================================================


def main_mcq(args) -> None:
    nacc_config = yaml.load(open(args.config), Loader=yaml.SafeLoader)
    demographics_cols = nacc_config["context"]
    imagev_cols = nacc_config["labels"]

    df = pd.read_csv(
        nacc_config["dataset_path"],
        low_memory=False,
        usecols=["NACCID", "findings", "filenames"]
        + demographics_cols
        + imagev_cols,
    )
    print(f"Loaded {len(df)} rows from NACC dataset")

    qa_df = generate_qa_dataset(
        df,
        imagev_cols,
        max_pairs_per_variable=1,
        question_index=args.question_index,
    )
    print(f"Generated {len(qa_df)} MCQ pairs")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    qa_df.to_csv(args.output, index=False)
    print(f"Saved MCQ pairs → {args.output}")
    print(qa_df["variable"].value_counts().to_string())


def main_convo(args) -> None:
    df = pd.read_csv(args.input)
    out = df_to_conversation_nacc(df, args.output, gpt_cols=None)
    print(f"Saved conversation JSON → {out}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="NACC data pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # mcq subcommand
    m = sub.add_parser(
        "mcq", help="Generate MCQ pairs from NACC imaging variables."
    )
    m.add_argument("--config", default="configs/datasets/nacc.yaml")
    m.add_argument("--output", default="dataset/naccqa/nacc_mcq_pairs_0.csv")
    m.add_argument("--question_index", type=int, default=0)

    # convo subcommand
    c = sub.add_parser(
        "convo", help="Convert NACC MCQ CSV to conversation JSON."
    )
    c.add_argument("--input", default="dataset/naccqa/nacc_mcq_pairs_0.csv")
    c.add_argument(
        "--output",
        default="dataset/naccqa/NACC_conversationsQAs_exploded.json",
    )

    args = parser.parse_args()
    if args.cmd == "mcq":
        main_mcq(args)
    else:
        main_convo(args)
