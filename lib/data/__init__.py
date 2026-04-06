# coding=utf-8
"""
lib/data — Data pipeline scripts for GH and NACC datasets.

Pipeline stages
---------------
GH dataset:
    gh.py parse    → condition_assignments.json  (report parsing + condition assignment)
    vqa.py         → vqa_pairs.json              (multi-tier VQA generation)
    gh.py explode  → gh_exploded.json            (QA explosion + finding matching)
    split.py vqa   → <COND>_train/val.json       (per-condition splits)

NACC dataset:
    nacc.py mcq    → nacc_mcq_pairs.csv          (MCQ generation from NACC variables)
    nacc.py convo  → NACC_conversationsQAs.json  (CSV → pipeline conversation JSON)
    qa_types.py expand  → *_expanded.json        (expand to 12 question types)
    qa_types.py review  → *_reviewed.json        (canonicalize answers)
    split.py nacc  → per-subset train/val/test   (patient-level stratified splits)
"""
