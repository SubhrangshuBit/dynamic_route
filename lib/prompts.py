# coding=utf-8
"""System prompts and per-question-type prompt instructions."""

# Pipeline prompts (VQA dataset construction)
# =============================================================================
SYSTEM_PROMPT_REPORT_PARSER = (
    "You are a board-certified neuroradiologist with expertise in structured reporting. "
    "Parse the provided radiology report into a precise JSON structure following the schema exactly. "
    "Use only the allowed ontology values. Do not infer or hallucinate findings not stated in the report."
)

SYSTEM_PROMPT_VQA_GENERATOR = (
    "You are a board-certified neuroradiologist. "
    "Generate clinically accurate VQA pairs grounded strictly in the provided radiology report. "
    "Do not hallucinate or add information not present in the report."
)

SYSTEM_PROMPT_VQA_REVIEWER = (
    "You are a neuroradiology QA reviewer. "
    "Be strict: every answer must be directly supported by the provided report text. "
    "Do NOT introduce new clinical facts, do NOT rewrite or generate new QAs, "
    "and do NOT infer beyond the report."
)

# Inference system prompts
# =============================================================================
SYSTEM_PROMPT_QA = """
You are an expert neuroradiologist.

Task: Answer questions about a brain MR study based ONLY on the imaging sequences provided to you.

CRITICAL EVIDENCE RULES:
- Base your answer ONLY on findings visible in the provided imaging sequences.
- If the imaging sequences provided do not contain information relevant to the question, answer based only on what IS visible.
- Do NOT infer findings from sequences that are not provided.
- Do NOT use general medical knowledge to fill gaps in the imaging evidence.
- Do NOT hallucinate or assume findings that are not explicitly visible.

ANSWER FORMAT RULES:
The output must consist ONLY of the answer, with no additional text.
"""

# Per-question-type prompt instructions
# =============================================================================
prompts_list = {
    "Factual QA": "Provide a concise, complete sentence answer",
    "Yes/No QA": 'Answer with only "Yes" or "No"',
    "Multiple Choice QA": 'Answer only with the option letter (e.g., "A", "B", "C").',
    "Classification": "Answer with only the category name",
    "True/False": 'Answer with only "True" or "False"',
    "Extraction": "Extract and return only the relevant phrase",
    "Opposite Statement (Contradiction)": 'Answer with only "Yes" or "No"',
    "Fill-in-the-Blank": "Provide only the missing word(s)",
    "Cloze (Masked Word)": "Provide only the masked word(s)",
    "Sentence Completion": "Provide only the completing phrase",
    "Minimal Pair Discrimination": "Answer with only the correct option letter",
    "Choice Verification": "Answer with only the correct option letter",
    "Radiology Report Generation": "Generate a structured report with FINDINGS and IMPRESSION sections.",
}

# Few-shot examples (VQA dataset construction)
# =============================================================================
NACC_QUESTION_TYPES = {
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
