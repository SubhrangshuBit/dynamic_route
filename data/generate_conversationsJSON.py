from collections import defaultdict
import os, csv
import glob
import json
from tqdm import tqdm
import re
import ast
import pandas as pd
from pathlib import Path
import numpy as np

# ----------------------------
# Helpers
# ----------------------------
def _s(x, dash="N/A"):
    """Stringify while handling NaN/None cleanly."""
    # print(x)
    if pd.isna(x):
        return dash
    return str(x).strip()

CONTEXT_SECTIONS = [
    "EXAMINATION",
    "TECHNIQUE",
    "COMPARISON",
    "INDICATION",
    "HISTORY",
]

CANONICAL_MODALITIES = {
    "T1", "T1CE", "T2", "FLAIR", "DWI", "ADC", "SWI",
    "T2_STAR", "MRA", "MRV", "PD", "DTI", "DCE_PITUITARY",
    "FIELDMAP", "LOCALIZER", "REFORMAT",
    "OTHER", "UNKNOWN_DIAGNOSTIC"
}

REFORMAT_RULES = [
    (r'\breform(at)?\b', "REFORMAT"),
    (r'\bmpr\b', "REFORMAT"),
    (r'\bmprage?\b', "T1"),   # true MPRAGE is a T1 sequence, not a reformat
    (r'\bmip\b', "REFORMAT"),
    (r'\b3d[_-]?recon\b', "REFORMAT"),
    (r'\brecon\b', "REFORMAT"),
    (r'\bprojection\b', "REFORMAT"),
    (r'\baxi?_mpr\b', "REFORMAT"),
    (r'\bcor_mpr\b', "REFORMAT"),
    (r'\bsag_mpr\b', "REFORMAT"),
    (r'\bhr_?cs\b', "REFORMAT"),
]

LOCALIZER_RULES = [
    r'survey',
    r'localizer',
    r'\bcalib(r)?',
    r'roi1',
    r'scout',
    r'locator',
    r'topo',
    r'localiser',
    r'\bloc\b',
    r'pca',     # Philips localizer sequence
]

PITUITARY_PATTERNS = [
    r'\bdinamico\b',
    r'\bdynamic\b',
    r'\bdce\b',
    r'\bph[1-4]\b',
    r'\bhipofise\b',
    r'\bhipófise\b',
    r'\bsella\b',
    r'\bselaturcic[ae]\b',
    r'\bpituitar[y|ia]\b'
]

MRV_PATTERNS = [
    r'\bvenosa\b',
    r'\bvenous\b',
    r'\bvenogram\b',
    r'\bvenography\b',
    r'\bmr?v\b',                # MRV, MVV, etc.
    r'\bven[\w-]*contrast',     # venous contrast variants
]

# Reusable rules (applied to both filename and SeriesDescription)
MODALITY_RULES = [
    (r'\b(fiesta(?:[-_]?c)?|ciss|truefisp|b[-_]?\s?ssfp|balanced[-_]?\s?ffe|b[-_ ]?\s?ffe|balanced[-_]?\s?fast[-_ ]?field[-_]?\s?echo)\b', "BSSFP"), # for visualizing cranial nerves, blood vessels, and inner ear/vestibulocochlear structures
    (r'(3d[_-]?sag[_-]?flair|t1[_-]?flair|t2[_-]?\s?flair|flair)', "FLAIR"),
    (r'(t1ce|t1wce|post[-_ ]?contrast|postcon|\+c|gad|gadolinium|c\+)', "T1CE"),
    (r'(fspgr|sag[-_]?mpr|mp[-_ ]?rage|mprage|spgr|t1w|[^a-z]t1[^a-z]?|t1[_-]?3d|3d[_-]?t1|t1)', "T1"),
    (r'(swi|swan|susceptibility)', "SWI"),
    (r'(t2\*|t2star|gre|star)', "T2_STAR"),
    (r'(t2w|[^a-z]t2[^a-z]?|tse_spair|de[_-]?tse[_-]?spair|2w[_-]?(tse|tse2d|tse3d)|(tse|tse2d|tse3d)[_-]?2w|propeller|t2)', "T2"),
    (r'(?<![a-z0-9])(?:d)?adc(?:map)?(?![a-z0-9])', "ADC"),
    (r'(?:dwi|diff|dw_ssh|(?:(?<![a-z0-9])|(?<=[a-z]))b[\s_=:-]?(?:0|800|1000)(?![a-z0-9]))', "DWI"),
    (r'(mra|angio|cow|car|tof)', "MRA"),
    (r'(venous|venosa|contrast[_-]?venous|cev|mr?v|venogr)', "MRV"),
    (r'(pdw|pd|proton[-_ ]?density)', "PD"),
    (r'(dti|tensor)', "DTI"),
    (r'(bold|fmri)', "FMRI")
]

SCANOPTIONS_RULES = [
    (r'(fsp_gems|fspgr|spgr|ir_gems|tfe|tfl3d|t1map)', "T1"),
    (r'(ir_gems|post|pos|gad|gadolinium|\+c)', "T1CE"),
]

CSV_FIELDS = ["path", "filename_infer", "json_infer", "final_infer"]

def append_mismatch_csv(row: dict, csv_path: str):
    """Append one mismatch row to csv_path, writing header if the file doesn't exist."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            w.writeheader()
        # ensure only known fields are written
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})

def infer_modality_from_text(text: str):
    text = text.lower()
    # print("Inferring modality from text:", text)
    # 1. LOCALIZER DETECTION
    for pat in LOCALIZER_RULES:
        if re.search(pat, text):
            return "LOCALIZER"

    # 2. REFORMAT / MPR DETECTION
    for pat, mod in REFORMAT_RULES:
        if re.search(pat, text):
            return mod

    # 3. TRUE MODALITIES (original rules)
    for pat, mod in MODALITY_RULES:
        if re.search(pat, text):
            return mod
    
    if "processed image" in text:
        return "OTHER"

    return "UNKNOWN_DIAGNOSTIC"

def infer_modality_from_path(p, csv_log_path=None):
    """
    Full modality inference using:
      - Filename
      - JSON metadata (SeriesDescription, ProtocolName, BIDSGuess)
      - Diffusion files (.bval/.bvec)
      - Fieldmap patterns
      - Pituitary dynamic contrast patterns

    Priority hierarchy:
       1. LOCALIZER
       2. REFORMAT
       3. FIELDMAP
       4. DCE_PITUITARY
       5. True diagnostic sequences (T1/T2/FLAIR/etc.)
       6. Diffusion (DWI/DTI)
       7. Fallback: UNKNOWN_DIAGNOSTIC
    """

    p = Path(p)

    # ---------------------------------------
    # Discard equalized / duplicate volumes
    # ---------------------------------------
    fname = p.name.lower()
    if fname.endswith("_eq_1.nii.gz") or fname.endswith("_eq_1.nii"):
        return "OTHER"

    stem = p.with_suffix("")  # Remove .gz safely
    # -----------------------------------------------------
    # 0. Diffusion detection from .bval/.bvec
    # -----------------------------------------------------
    bval = stem.as_posix().replace(".nii", ".bval")
    bvec = stem.as_posix().replace(".nii", ".bvec")

    if os.path.exists(bval):
        if os.path.exists(bvec):
            try:
                vecs = open(bvec).read().strip().split()
                if len(set(vecs)) > 1:
                    return "DTI"
            except:
                pass
        return "DWI"

    # -----------------------------------------------------
    # Load JSON metadata (if available)
    # -----------------------------------------------------
    desc = proto = scanopt = ""
    bids_guess = []
    image_type = []
    echo_time = None

    jsonpath = stem.as_posix().replace(".nii", ".json")
    if os.path.exists(jsonpath):
        try:
            data = json.load(open(jsonpath))
            desc = data.get("SeriesDescription", "") or ""
            proto = data.get("ProtocolName", "") or ""
            scanopt = data.get("ScanOptions", "") or ""
            bids_guess = data.get("BidsGuess", []) or []
            image_type = data.get("ImageType", []) or []
            echo_time = data.get("EchoTime", None)
        except:
            pass

    
    # Build unified metadata text
    meta_text = (
        f"{p.name} {desc} {proto} {scanopt} {image_type}".lower()
    )
    infer_mod = infer_modality_from_text(meta_text)

    # print("Inferred modality from text:", infer_mod, "for meta_text:", meta_text)
    if infer_mod not in [None, "OTHER", "UNKNOWN_DIAGNOSTIC"]:
        return infer_mod

    # -----------------------------------------------------
    # 3. FIELDMAP detection
    # -----------------------------------------------------
    fieldmap_terms = ["fmap", "fieldmap", "b0map", "magnitude1", "magnitude2", "phase1", "phase2"]

    if any(t in meta_text for t in fieldmap_terms):
        return "FIELDMAP"

    if isinstance(bids_guess, list):
        if any("fmap" in bg.lower() for bg in bids_guess):
            return "FIELDMAP"

    # Philips/GE fieldmap signature: TE < 6 ms & FFE gradient echo
    if echo_time is not None:
        try:
            if float(echo_time) < 0.006 and any("ffe" in it.lower() for it in image_type):
                return "FIELDMAP"
        except:
            pass

    # -----------------------------------------------------
    # 4. Pituitary dynamic contrast detection (DCE_PITUITARY)
    # -----------------------------------------------------
    
    for pat in PITUITARY_PATTERNS:
        if re.search(pat, meta_text, flags=re.IGNORECASE):
            return "DCE_PITUITARY"
    # -----------------------------------------------------
    # 5. MRV detection (venography)
    # -----------------------------------------------------
    for pat in MRV_PATTERNS:
        if re.search(pat, meta_text, flags=re.IGNORECASE):
            return "MRV"
        
    # GE venous TOF hint
    if "vasctof_gems" in meta_text and re.search(r'\bven', meta_text):
        return "MRV"

    # ---------------------------------------
    # Apply SCANOPTIONS_RULES
    # ---------------------------------------
    for pat, mod in SCANOPTIONS_RULES:
        if re.search(pat, scanopt.lower()):
            return mod

    # # -----------------------------------------------------
    # # 6. True diagnostic modalities (T1/T2/FLAIR/etc.)
    # # -----------------------------------------------------
    # # Use infer_modality_from_text() once on combined metadata
    # diag_mod = infer_modality_from_text(meta_text)
    # if diag_mod not in ["OTHER", "UNKNOWN_DIAGNOSTIC"]:
    #     return diag_mod

    # -----------------------------------------------------
    # Fallback
    # -----------------------------------------------------
    return "UNKNOWN_DIAGNOSTIC"


def infer_case_modality(report_text, study_description, series_modalities):
    txt = f"{study_description} {report_text}".lower()

    if "mra" in txt or "angiograph" in txt or "tof" in txt:
        return "MRA"
    if "mrv" in txt:
        return "MRV"
    if any(m in series_modalities for m in ["T1", "T1CE", "T2", "FLAIR", "DWI", "ADC"]):
        return "MULTISEQUENCE_MRI"
    return "UNKNOWN_EXAM"
            

def parse_image_modalities(cell, filepath, fallback_modality=None, csv_log_path=None):
    """
    Accepts several shapes:
      - dict mapping {path: modality}
      - dict mapping {modality: [paths, ...]}   <-- NEW
      - list of {path, modality} dicts
      - list of paths (modality inferred or fallback_modality used)
      - JSON string / Python literal string for the above
      - delimited string of paths, separated by ';' or ','
    Returns: (paths_list, {path: modality})
    """
    # Normalize input
    obj = cell
    if isinstance(cell, str):
        s = cell.strip()
        # Try JSON first
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            # Try Python literal (list/dict)
            try:
                obj = ast.literal_eval(s)
            except Exception:
                # Fallback: treat as a delimited list of paths
                parts = [p.strip() for p in re.split(r';|,', s) if p.strip()]
                obj = parts

    paths, modality_map = [], {}

    # ---------- dict forms ----------
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Case A: {modality: [paths]}
            if isinstance(v, (list, tuple, set)) or (isinstance(v, dict) and any(key in v for key in ("paths", "files"))):
                # Allow nested {"paths":[...]} or {"files":[...]}
                if isinstance(v, dict):
                    seq = v.get("paths") or v.get("files") or []
                else:
                    seq = v
                mod = _s(k, dash=None)
                for p in seq:
                    p = str(p).strip()
                    if not p:
                        continue
                    abspath = os.path.join(filepath, p)
                    paths.append(abspath)
                    modality_map[abspath] = infer_modality_from_path(abspath, csv_log_path=csv_log_path)
                continue

            # Case B: {path: modality} (original behavior)
            p = str(k).strip()
            if not p:
                continue
            m = v
            paths.append(p)
            modality_map[p] = _s(m, dash=infer_modality_from_path(p, csv_log_path=csv_log_path))
        return paths, modality_map

    # ---------- list form ----------
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                # Supports {"path": "...", "modality": "T1"} OR {"p": "...", "m": "..."}
                p = item.get("path") or item.get("p") or item.get("file") or item.get("f")
                m = item.get("modality") or item.get("m") or item.get("type") or item.get("t")
                if p:
                    p = str(p).strip()
                    paths.append(p)
                    modality_map[p] = _s(m, dash=infer_modality_from_path(p, csv_log_path=csv_log_path))
            else:
                # assume it's a filepath
                p = str(item).strip()
                if p:
                    paths.append(p)
                    modality_map[p] = infer_modality_from_path(p, csv_log_path=csv_log_path)
        return paths, modality_map

    # ---------- single path string ----------
    if isinstance(obj, str) and obj:
        p = obj.strip()
        paths = [p]
        modality_map = {p: (infer_modality_from_path(p, csv_log_path=csv_log_path))}
        return paths, modality_map

    # ---------- Nothing usable ----------
    return [], {}


def build_clinical_contextNACC(row):
    """
    Build a simple clinical context string for NACC rows.
    The `context` column in the NACC CSVs is a stringified dict like:
      "{'age': 83, 'sex': 'Male', 'education': 16, 'race': 'White'}"
    """
    ctx = row.get("context", "")

    ctx_dict = {}
    if isinstance(ctx, str):
        try:
            ctx_dict = ast.literal_eval(ctx)
        except Exception:
            ctx_dict = {}
    elif isinstance(ctx, dict):
        ctx_dict = ctx

    age = ctx_dict.get("age", "")
    sex = str(ctx_dict.get("sex", "")).lower()
    race = str(ctx_dict.get("race", "")).lower()
    education = ctx_dict.get("education", "")

    context = (
        "Clinical context:\n"
        f"{age}-year-old {race} {sex} with {education} years of education."
    )
    return context

def df_to_conversation_jsonNACC(datadir: str, out_path: str):
    """
    Read all NACC MCQ CSV files from `datadir` and write a single
    JSON file in the same schema as
    `GradientHealth_1000samples_QA_testing.json`.

    Expected CSV columns (see `nacc_mcq_pairs_new_*.csv`):
      - question, options, correct_answer, explanation
      - variable, variable_definition, value, value_meaning
      - naccid, context, image, dataset, source, generated_at
    """
    # Discover and load all NACC CSVs in the dataset directory
    csv_pattern = os.path.join(datadir, "nacc_mcq_pairs_new_*.csv")
    csv_files = sorted(glob.glob(csv_pattern))
    if not csv_files:
        raise FileNotFoundError(f"No NACC CSV files found with pattern: {csv_pattern}")

    # Attach question type ID from filename, e.g. nacc_mcq_pairs_new_0.csv -> 0
    df_list = []
    for p in csv_files:
        base = os.path.basename(p)
        stem = os.path.splitext(base)[0]
        # handle possible double extensions, though here it's just .csv
        stem = stem.split(".")[0]
        try:
            qtype_id = int(stem.split("_")[-1])
        except Exception:
            qtype_id = 3  # sensible default
        tmp = pd.read_csv(p)
        tmp["qtype_id"] = qtype_id
        df_list.append(tmp)

    df = pd.concat(df_list, ignore_index=True)

    records = []

    # Group questions by NACC ID so each case becomes one record
    for nacc_id, group in df.groupby("naccid"):
        first = group.iloc[0]

        # Parse the image column which is a stringified dict:
        # {"MODALITY":[path1, ...], ...}
        img_raw = first.get("image", "{}")
        try:
            img_obj = ast.literal_eval(img_raw) if isinstance(img_raw, str) else (img_raw or {})
        except Exception:
            img_obj = {}

        image_paths = []
        if isinstance(img_obj, dict):
            for v in img_obj.values():
                if isinstance(v, (list, tuple)):
                    image_paths.extend([str(p) for p in v])

        # Build modality_map similar to GradientHealth, using path-level inference
        modality_map = {}
        for p in image_paths:
            try:
                modality_map[p] = p.split("/")[-3]
                if modality_map[p] == "Unknown":
                    modality_map[p] = "UNKNOWN_DIAGNOSTIC"
            except Exception:
                modality_map[p] = "UNKNOWN_DIAGNOSTIC"

        # Conversations block
        human = {
            "from": "human",
            "value": build_clinical_contextNACC(first),
        }
        # For NACC there is no narrative report; we leave GPT text empty
        gpt = {
            "from": "gpt",
            "value": "",
        }

        # QAs block – mirror the structure in GradientHealth QA JSON
        qas = []
        for _, row in group.iterrows():
            report_sentence = _s(row.get("value_meaning")) or _s(row.get("variable_definition"))
            qa_entry = {
                "Source Variable": row.get("variable"),
                "Question Type ID": int(row.get("qtype_id", -1)),  # from CSV filename, -1 for unknown
                "Question Type": "Multiple Choice QA",
                "Question": _s(row.get("question")) + "\n" + _s(row.get("options")),
                "Answer": _s(row.get("correct_answer")),
                "Answer Text": report_sentence,
            }
            qas.append(qa_entry)

        rec = {
            "ID": _s(first.get("naccid")),
            "3Dimage": image_paths,
            "conversations": [human, gpt],
            "modality_map": modality_map,
            "QAs": qas,
        }
        records.append(rec)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return out_path


if __name__ == "__main__":
    # ----------------------------
    # NACC
    # ----------------------------  
    datadir = "./dataset/naccqa/"
    out_path = "./dataset/naccqa/NACC_conversationsQAs.json"
    df_to_conversation_jsonNACC(datadir, out_path)
