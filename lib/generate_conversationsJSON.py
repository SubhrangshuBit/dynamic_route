import re, os, ast, csv, json
import pandas as pd

from tqdm import tqdm
from pathlib import Path

# ----------------------------
# Helpers
# ----------------------------
def _s(x, dash="N/A"):
    """Stringify while handling NaN/None cleanly."""
    # print(x)
    if pd.isna(x):
        return dash
    return str(x).strip()

CANONICAL_MODALITIES = {
    "T1", "T1CE", "T2", "FLAIR", "DWI", "ADC", "SWI",
    "T2_STAR", "MRA", "MRV", "PD", "DTI", "DCE_PITUITARY",
    "FIELDMAP", "LOCALIZER", "REFORMAT",
    "OTHER", "UNKNOWN_DIAGNOSTIC"
}

def infer_modality_from_path(p, csv_log_path=None):
    """
    Infer the modality from the filename
    """
    modality = p.split("/")[-3]
    if modality in CANONICAL_MODALITIES:
        return modality
    else:
        return "UNKNOWN_DIAGNOSTIC"
            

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

def build_clinical_context_nacc(row):
    key_context = eval(row.get("context"))
    age = _s(key_context.get('age'))
    race = _s(key_context.get('race').lower())
    sex = _s(key_context.get('sex').lower())
    education = _s(key_context.get('education'))
    
    # Keep phrasing close to your example: "Clinical context:"
    context = (
        "Clinical context:"
        + f"{age} years old {race} {sex} with {education} years of education."
    )
    return context

def build_gpt_ground_truth(row, cols=["FINDINGS"]):
    """Choose IMPRESSION if present, else fall back to Report Text."""
    if cols == ["FINDINGS"]:
        txt = [f"{col}: {_s(row.get(col))}" for col in cols]
        return "\n\n".join(txt)
    else:
        return ""

def df_to_conversation_nacc(df: pd.DataFrame, out_path: str, gpt_cols=["FINDINGS"]):
    
    records = []
    csv_log = os.path.join(os.path.dirname(out_path), "nacc_modality_mismatches.csv")
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing NACC rows"):
        image_files = []
        imaging_evidence = ast.literal_eval(row['image'])
        for key, value in imaging_evidence.items():
            if isinstance(value, list):
                image_files.extend(value)
            else:
                image_files.append(value)

        # Parse images & modality map
        # NOTE: NACC has no filepath, so we pass an empty string
        images, modality_map = parse_image_modalities(
            image_files, filepath="", fallback_modality=None, csv_log_path=csv_log
        )

        # Build conversations
        human = {
            "from": "human",
            "value": build_clinical_context_nacc(row)
        }
        gpt = {
            "from": "gpt",
            "value": build_gpt_ground_truth(row, cols=gpt_cols)
        }

        qas = {
            "Source Variable": row.get('variable', ''),
            "Variable Definition": row.get('variable_definition', ''),
            "Question Type ID": row.get('question_type_id', 0),
            "Question Type": row.get('question_type', ''),
            "Question": row.get('question', '') + "\n" + row.get('options', ''),
            "Answer": row.get('correct_answer', ''),
            "Answer Text": row.get('explanation', ''),
        }

        rec = {
            "ID": str(row['naccid']),
            "3Dimage": images,
            "conversations": [human, gpt],
            "modality_map": modality_map,
            "QAs": [qas],
        }
        records.append(rec)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return out_path


if __name__ == "__main__":
    # ----------------------------
    # NACC
    # ----------------------------
    df = pd.read_csv("dataset/naccqa/nacc_mcq_pairs_0.csv")
    out_path = "dataset/naccqa/NACC_conversationsQAs_exploded.json"
    gpt_cols = None
    df_to_conversation_nacc(df, out_path, gpt_cols=gpt_cols)
