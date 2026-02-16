#!/usr/bin/env python
# coding=utf-8

import os
import re
import sys
import json
import asyncio
import random
import logging
from datetime import datetime
from argparse import ArgumentParser

import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm
import nltk
from nltk.tokenize import sent_tokenize
from openai import AsyncOpenAI, DefaultAioHttpClient


nltk.download('punkt')


def extract_findings_impression(text: str):
    """
    Extract FINDINGS and IMPRESSION sections from radiology report text.
    Returns: (findings, impression)
    """
    if not isinstance(text, str):
        return "", ""

    # Normalize whitespace
    t = text.strip()

    # Regex patterns (non-greedy, stop at next section header or end)
    findings_pattern = re.compile(
        r"FINDINGS\s*:?\s*(.*?)(?=\n\s*(IMPRESSION|CONCLUSION|ASSESSMENT)\s*:|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    impression_pattern = re.compile(
        r"(IMPRESSION|CONCLUSION|ASSESSMENT)\s*:?\s*(.*?)(?=\n\s*[A-Z ]+\s*:|\Z)",
        re.IGNORECASE | re.DOTALL,
    )

    findings_match = findings_pattern.search(t)
    impression_match = impression_pattern.search(t)

    findings = findings_match.group(1).strip() if findings_match else ""
    impression = impression_match.group(2).strip() if impression_match else ""

    return findings, impression


# --- Question types ---
# Pre-defined question types
question_types = {
    1: {
        "name": "Factual QA",
        "examples": [
            {
                "sentence": "No mass or acute hemorrhage is detected.",
                "question": "Are there any masses or signs of acute hemorrhage?",
                "answer": "No mass or acute hemorrhage is detected."
            },
            {
                "sentence": "Mastoids are clear.",
                "question": "What is the condition of the mastoid air cells?",
                "answer": "They are clear."
            },
            {
                "sentence": "The vertebral arteries are codominant and unremarkable.",
                "question": "Which characteristics are noted for the vertebral arteries?",
                "answer": "They are codominant and unremarkable."
            }
        ]
    },

    2: {
        "name": "Yes/No QA",
        "examples": [
            {
                "sentence": "Bilateral hippocampal atrophy.",
                "question": "Is there atrophy of the bilateral hippocampi?",
                "answer": "Yes"
            },
            {
                "sentence": "No foci of restricted diffusion to suggest acute infarction.",
                "question": "Is there evidence of acute infarction?",
                "answer": "No"
            },
            {
                "sentence": "Extracranial internal carotid arteries are normal in caliber.",
                "question": "Do the extracranial internal carotid arteries have a normal caliber?",
                "answer": "Yes"
            }
        ]
    },

    3: {
        "name": "Multiple Choice QA",
        "examples": [
            {
                "sentence": "Mastoids are clear.",
                "question": "Which description applies to the mastoid air cells? (A) Clear (B) Opacified",
                "answer": "A"
            },
            {
                "sentence": "Major flow voids are unremarkable.",
                "question": "How are the major flow voids characterized? (A) Enlarged (B) Unremarkable (C) Narrowed (D) Unidentified",
                "answer": "B"
            },
            {
                "sentence": "Mild mucosal thickening in the ethmoidal air cells.",
                "question": "What is observed in the ethmoidal air cells? (A) Clear (B) Mild mucosal thickening (C) Mass lesion",
                "answer": "B"
            }
        ]
    },

    4: {
        "name": "Classification",
        "examples": [
            {
                "sentence": "Mastoids are clear.",
                "question": "Do the mastoid air cells appear normal or abnormal?",
                "answer": "Normal"
            },
            {
                "sentence": "Diffuse generalized parenchymal volume loss with disproportionate volume loss within the bilateral temporal and parietal lobes.",
                "question": "How should the parenchymal volume be classified: preserved or atrophic?",
                "answer": "Atrophic"
            },
            {
                "sentence": "The visualized common carotid arteries and bifurcations are normal caliber.",
                "question": "Are the common carotid arteries of normal caliber or abnormal?",
                "answer": "Normal"
            }
        ]
    },


    5: {
        "name": "True/False",
        "examples": [
            {
                "sentence": "There is a partially empty sella.",
                "question": "A partially empty sella is present. Is this finding True or False?",
                "answer": "True"
            },
            {
                "sentence": "No mass or acute hemorrhage is detected.",
                "question": "True or False: There is evidence of acute hemorrhage.",
                "answer": "False"
            },
            {
                "sentence": "Bilateral MCAs and ACAs are normal caliber.",
                "question": "Is the following statement true or false? Both MCAs and ACAs show normal caliber.",
                "answer": "True"
            }
        ]
    },

    6: {
        "name": "Extraction",
        "examples": [
            {
                "sentence": "The vertebral arteries are codominant and unremarkable.",
                "question": "How are the vertebral arteries characterized?",
                "answer": "Codominant and unremarkable."
            },
            {
                "sentence": "Diffuse generalized parenchymal volume loss with disproportionate volume loss within the bilateral temporal and parietal lobes.",
                "question": "What abnormality is observed in the bilateral temporal and parietal lobes?",
                "answer": "Disproportionate volume loss."
            },
            {
                "sentence": "Mild mucosal thickening in the ethmoidal air cells.",
                "question": "Which finding is described in the ethmoidal air cells?",
                "answer": "Mild mucosal thickening."
            }
        ]
    },

    7: {
        "name": "Opposite Statement (Contradiction)",
        "examples": [
            {
                "sentence": "No mass or acute hemorrhage is detected.",
                "question": "Imaging shows a mass or acute hemorrhage. Is this statement correct?",
                "answer": "No"
            },
            {
                "sentence": "Mastoids are clear.",
                "question": "The mastoid air cells appear opacified. Is that true?",
                "answer": "No"
            },
            {
                "sentence": "The visualized common carotid arteries and bifurcations are normal caliber.",
                "question": "The common carotid arteries are of abnormal caliber. Does this match the findings?",
                "answer": "No"
            }
        ]
    },

    8: {
        "name": "Fill-in-the-Blank",
        "examples": [
            {
                "sentence": "Mastoids are clear.",
                "question": 'Fill in: "Mastoid ___ are clear."',
                "answer": "Air cells"
            },
            {
                "sentence": "Diffuse generalized parenchymal volume loss.",
                "question": 'Fill in the missing word: "Diffuse generalized parenchymal ___ loss."',
                "answer": "Volume"
            },
            {
                "sentence": "No focal skull lesion is detected.",
                "question": 'Complete the statement: "No ___ skull lesion is detected."',
                "answer": "Focal"
            }
        ]
    },

    9: {
        "name": "Cloze (Masked Word)",
        "examples": [
            {
                "sentence": "Mastoids are clear.",
                "question": "The [MASK] of the mastoids are clear.",
                "answer": "Air cells"
            },
            {
                "sentence": "There is a partially empty sella.",
                "question": "There is a partially [MASK] sella.",
                "answer": "Empty"
            },
            {
                "sentence": "Bilateral hippocampal atrophy.",
                "question": "Bilateral hippocampal [MASK].",
                "answer": "Atrophy"
            }
        ]
    },

    10: {
        "name": "Sentence Completion",
        "examples": [
            {
                "sentence": "Bilateral hippocampal atrophy.",
                "question": "Complete the finding: “Bilateral ____ ____.”",
                "answer": "Hippocampal atrophy"
            },
            {
                "sentence": "No mass or acute hemorrhage is detected.",
                "question": "Complete the sentence: “No ____ or ____ ____ is detected.”",
                "answer": "Mass or acute hemorrhage"
            },
            {
                "sentence": "There is a partially empty sella.",
                "question": "Complete: “There is a ____ ____ ____.”",
                "answer": "Partially empty sella"
            }
        ]
    },

    11: {
        "name": "Minimal Pair Discrimination",
        "examples": [
            {
                "sentence": "Bilateral hippocampal atrophy.",
                "question": "Which is correct according to the imaging? (A) Bilateral hippocampal atrophy. (B) Bilateral hippocampal hypertrophy.",
                "answer": "A"
            },
            {
                "sentence": "Mastoids are clear.",
                "question": "Which matches the sentence? (A) The mastoid air cells are opacified. (B) The mastoid air cells are clear.",
                "answer": "B"
            },
            {
                "sentence": "No focal skull lesion is detected.",
                "question": "Which is correct? (A) No focal skull lesion is detected. (B) A focal skull lesion is detected.",
                "answer": "A"
            }
        ]
    },

    12: {
        "name": "Choice Verification",
        "examples": [
            {
                "sentence": "Bilateral lens replacements, otherwise the orbits are unremarkable.",
                "question": "Which option accurately reflects the imaging findings? (A) Bilateral lens replacements, otherwise the orbits are unremarkable. (B) Bilateral lens are intact with no replacements noted.",
                "answer": "A"
            },
            {
                "sentence": "The vertebral arteries are codominant and unremarkable.",
                "question": "Select the statement that correctly describes the vertebral arteries: (A) The vertebral arteries are codominant and unremarkable. (B) The vertebral arteries are stenotic.",
                "answer": "A"
            },
            {
                "sentence": "Diffuse generalized parenchymal volume loss with disproportionate volume loss within the bilateral temporal and parietal lobes.",
                "question": "Which choice best matches the reported imaging findings? (A) Diffuse generalized parenchymal volume loss with disproportionate loss in bilateral temporal and parietal lobes. (B) Normal brain parenchymal volume.",
                "answer": "A"
            }
        ]
    }
}
question_type_ids = list(question_types.keys())


# --- Logging stream ---
class CustomStream:
    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, 'a') as file:
            file.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


# --- OpenAI async call ---
async def get_response(message):
    model_id = "Qwen/Qwen3-Next-80B-A3B-Instruct"
    temperature = 0.7
    top_p = 0.8
    max_tokens = 8192
    client_kwargs = dict(
        api_key="token-abc123",
        base_url="http://localhost:8000/v1",
        timeout=1200,
        max_retries=100,
    )
    async with AsyncOpenAI(**client_kwargs, http_client=DefaultAioHttpClient()) as client:
        response = await client.chat.completions.create(
            model=model_id,
            messages=message,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
    return response


# --- Process a single report ---
async def process_report(row, semaphore):
    async with semaphore:
        ID = row.get("ID", "")
        images = row.get("3Dimage", "")
        human = row.get("human", "")
        gpt = row.get("gpt", "")
        modality_map = row.get("modality_map", "")
        findings, impression = extract_findings_impression(gpt)

        findings = str(findings).replace("\n", " ")
        findings = re.sub(r"\s+", " ", findings).strip()
        impression = str(impression).replace("\n", " ")
        impression = re.sub(r"\s+", " ", impression).strip()
        text = findings + " " + impression
        text = re.sub(r"\s+", " ", text).strip()

        sentences = sent_tokenize(text)
        print(f"ID {ID}, Number of sentences: {len(sentences)}.")

        report_qas = []
        for sen in sentences:
            if sen in findings:
                section = "findings"
            elif sen in impression:
                section = "impression"
            else:
                section = "unknown"

            # selected_id = random.choice(question_type_ids)
            for selected_id in question_type_ids:
                selected_qtype = question_types[selected_id]
                qtype = selected_qtype['name']
                examples = selected_qtype['examples']

                format_examples = "<EXAMPLES>\n\n"
                for example in examples:
                    format_examples += (f"<FINDING>{example['sentence']}</FINDING>\n"
                                        f"<QUESTION>{example['question']}</QUESTION>\n"
                                        f"<ANSWER>{example['answer']}</ANSWER>\n\n")
                format_examples += "</EXAMPLES>"

                question, answer, response, feedback = "", "", "", None
                TERMINATION_KEYWORD = "<DECISION>APPROVED</DECISION>"
                
                max_attempts = 10
                attempt = 0
                while TERMINATION_KEYWORD not in response and attempt < max_attempts:
                    attempt += 1

                    # QA generation
                    if feedback is None:
                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are a board-certified neuroradiologist. "
                                    "Your expertise is in diagnosing and characterizing abnormalities of the brain, and broadly, "
                                    "disorders of the nervous system using neuroimaging techniques such as MRI. "
                                    "You must provide precise, clinically accurate, and evidence-based information."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Relevant neuroimaging finding: <FINDING>{sen}</FINDING>\n\n"
                                    "Your task: Generate ONE question-answer (QA) pair directly "
                                    "based on this neuroimaging finding.\n\n"
                                    "Requirements:\n"
                                    "1. The question must be clinically meaningful and explicitly framed in relation to the patient's imaging data (e.g., T1, T2, FLAIR, DWI, etc.).\n"
                                    "2. The answer should be concise, accurate, and derived from the provided finding.\n"
                                    f"3. The question type should be {qtype} and here are some examples: {format_examples}.\n"
                                    "4. Do NOT introduce new details, speculate or add context that is not present in the finding.\n\n"
                                    "Output format:\n"
                                    "<QUESTION>Your question here</QUESTION>\n"
                                    "<ANSWER>Your answer here</ANSWER>"
                                )
                            }
                        ]
                    else:
                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are a board-certified neuroradiologist. "
                                    "Your expertise is in diagnosing and characterizing abnormalities of the brain, and broadly, "
                                    "disorders of the nervous system using neuroimaging techniques such as MRI. "
                                    "You must provide precise, clinically accurate, and evidence-based information."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Relevant neuroimaging finding: <FINDING>{sen}</FINDING>\n\n"
                                    "Previously generated question-answer pair: "
                                    f"<QUESTION>{question}</QUESTION>\n"
                                    f"<ANSWER>{answer}</ANSWER>\n"
                                    f"The feedback from the reviewer is: {feedback}\n\n"
                                    f"Your task: Generate ONE question-answer (QA) pair directly based on this neuroimaging finding.\n\n"
                                    "Requirements:\n"
                                    "1. The question must be clinically meaningful and explicitly framed in relation to the neuroimaging data (i.e., T1, T2, FLAIR, DWI, etc.).\n"
                                    "2. The answer should be concise, accurate, and derived from the provided finding.\n"
                                    f"3. The question type should be {qtype} and here are some examples: {format_examples}.\n"
                                    "4. Do NOT introduce new details, speculate or add context that is not present in the finding.\n\n"
                                    "Output format:\n"
                                    "<QUESTION>Your question here</QUESTION>\n"
                                    "<ANSWER>Your answer here</ANSWER>"
                                )
                            }
                        ]
                    response = await get_response(messages)
                    response = response.choices[0].message.model_dump()["content"]

                    question_match = re.findall(r"<QUESTION>\s*(.*?)\s*</QUESTION>", response, flags=re.DOTALL)
                    if question_match:
                        question = question_match[-1].strip()
                        print('Report sentence:\n', sen)
                        print('Report sentence section:\n', section)
                        print('The selected question type:\n', qtype)
                        print('The generated question:\n', question)

                    answer_match = re.findall(r"<ANSWER>\s*(.*?)\s*</ANSWER>", response, flags=re.DOTALL)
                    if answer_match:
                        answer = answer_match[-1].strip()
                        print('The corresponding answer:\n', answer, "\n")

                    # Reviewer
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a board-certified neuroradiologist tasked with rigorously "
                                "reviewing a single question-answer (QA) pair produced by another "
                                "neuroradiologist. Be strict, evidence-based, and clinically precise. "
                                "Do NOT introduce any new clinical facts, do NOT rewrite or generate "
                                "new QAs, and do NOT infer beyond the provided finding."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Relevant neuroimaging finding: <FINDING>{sen}</FINDING>\n\n"
                                "Question-answer pair generated by the neuroradiologist:\n"
                                f"<QUESTION>{question}</QUESTION>\n"
                                f"<ANSWER>{answer}</ANSWER>\n\n"
                                "Please carefully evaluate the question and answer. "
                                "If the question-answer pair is fully supported by the provided finding, "
                                "respond EXACTLY as:\n<DECISION>APPROVED</DECISION>\n\n"
                                "If any problem exists, respond EXACTLY as:\n"
                                "<DECISION>REVISION REQUIRED</DECISION>\n"
                                "<FEEDBACK>Your feedback here</FEEDBACK>\n"
                                "Rules for your evaluation and output:\n"
                                "1. Do NOT invent or add new information.\n"
                                "2. Do NOT propose or generate new QAs.\n"
                                "3. Check that the question is directly answerable from the provided finding.\n"
                                "4. Check that the answer is strictly supported (i.e., no hallucination, no speculation).\n"
                                "5. Use only the required tags with no extra text outside them."
                            )
                        }
                    ]
                    response = await get_response(messages)
                    response = response.choices[0].message.model_dump()["content"]
                    print('Response from the Reviewer: ', response, '\n\n')

                    feedback_match = re.findall(r"<FEEDBACK>\s*(.*?)\s*</FEEDBACK>", response, flags=re.DOTALL)
                    feedback = feedback_match[-1].strip() if feedback_match else None
                    print('Feedback from the Reviewer: ', feedback, '\n\n')

                    if TERMINATION_KEYWORD in response:
                        break

                if TERMINATION_KEYWORD not in response:
                    print(f"QA not approved after {max_attempts} attempts for sentence: {sen}")
                    feedback = "QA not approved"

                if feedback != "QA not approved":
                    report_qas.append({
                        "Report Sentence": sen, 
                        "Source Section": section,
                        "Question Type ID": selected_id,
                        "Question Type": qtype, 
                        "Question": question, 
                        "Answer": answer,
                        "Number of Attempts": attempt
                    })

        # Return the processed report
        return {
            "ID": ID,
            "3Dimage": images,
            "conversations" : [ 
                {
                    "from": "human",
                    "value": human
                },
                {
                    "from": "gpt",
                    "value": gpt
                },
            ],
            "modality_map": modality_map,
            "QAs": report_qas
        }


async def main(args, data, dir, output_file):
    semaphore = asyncio.Semaphore(256)
    batch_size = 256
    batch_data = []
    batch_index = 0
    all_data = []

    tasks = [process_report(row, semaphore) for _, row in data.iterrows()]

    # tqdm progress bar over completed reports
    for result in tqdm_asyncio.as_completed(
        tasks,
        total=len(tasks),
        desc="Processing reports"
    ):
        report = await result
        batch_data.append(report)
        all_data.append(report)

        if len(batch_data) >= batch_size:
            batch_index += 1
            batch_file = os.path.join(
                dir, output_file.replace(".json", f"_batch_{batch_index}.json")
            )
            with open(batch_file, "w") as f:
                json.dump(batch_data, f, indent=2)

            print(f"Saved batch {batch_index} with {len(batch_data)} reports")
            batch_data = []

    # Save remaining batch
    if batch_data:
        batch_index += 1
        batch_file = os.path.join(
            dir, output_file.replace(".json", f"_batch_{batch_index}.json")
        )
        with open(batch_file, "w") as f:
            json.dump(batch_data, f, indent=2)

        print(f"Saved final batch {batch_index} with {len(batch_data)} reports")

    # Save full dataset
    full_file = os.path.join(dir, output_file)
    with open(full_file, "w") as f:
        json.dump(all_data, f, indent=2)

    print(f"Saved total {len(all_data)} reports to {full_file}")


# --- Entry point ---
if __name__ == "__main__":
    parser = ArgumentParser(description='User arguments')
    parser.add_argument("--result_dir", type=str, default="RUNNING_LOGS_QA_GENERATION_ALL_TRAINING_CASES")
    args = parser.parse_args()

    time_now = datetime.now()
    dir = os.path.join(args.result_dir, time_now.strftime("%Y-%m-%d"))
    os.makedirs(dir, exist_ok=True)

    name = time_now.strftime("%H-%M-%S.log.txt")
    path = os.path.join(dir, name)

    logging.basicConfig(
        filename=path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = CustomStream(path, sys.stdout)
    sys.stdout = stream

    input_file = "GradientHealth_conversationsALL.json"
    output_file = input_file.replace(".json", "") + "_QAs.json"

    rows = []
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for sample in data:
        row = {}
        
        row["ID"] = sample.get("ID", "")

        # Join image paths into one string
        row["3Dimage"] = sample.get("3Dimage")

        # Join modality map into a compact string: path=modality||path=modality
        row["modality_map"] = sample.get("modality_map", {})

        # Extract conversations
        conv = sample.get("conversations", [])

        if len(conv) >= 1:
            row["human"] = conv[0].get("value", "")
        else:
            row["human"] = ""

        if len(conv) >= 2:
            row["gpt"] = conv[1].get("value", "")
        else:
            row["gpt"] = ""

        rows.append(row)

    # Create DataFrame and save
    df_data = pd.DataFrame(rows)

    asyncio.run(main(args, df_data, dir, output_file))
    sys.stdout = sys.__stdout__
