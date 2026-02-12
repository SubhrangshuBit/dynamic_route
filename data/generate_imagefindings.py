import numpy as np
import pandas as pd
import json
import os
from icecream import ic
import torch
# from vllm import LLM
os.environ['HF_HOME'] = '/projectnb/vkolagrp/sbit/huggingface'
os.environ['HF_CACHE'] = '/projectnb/vkolagrp/sbit/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/projectnb/vkolagrp/sbit/huggingface'
print("TRANSFORMERS_CACHE:", os.environ['TRANSFORMERS_CACHE'])
# from huggingface_hub import InferenceClient
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForImageTextToText
import ast
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype="float16", # "bfloat16" if your GPU supports it
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",        # or "fp4"
# )

# model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    # quantization_config=bnb_config,
    torch_dtype=torch.float16 if torch.cuda.is_available() else None,
    device_map=None,
    ).to(device)
# model = LLM(model_name, tensor_parallel_size=1, max_model_len=32768, dtype='half')

# sampling_params = model.get_default_sampling_params()
top_k, top_p, temperature = 20, 0.8, 0.7
# Set sampling parameters
# sampling_params.max_tokens = 5000
# sampling_params.min_tokens = 1
# if temperature is not None:
#     sampling_params.temperature = temperature
# if top_p is not None:
#     sampling_params.top_p = top_p
# if top_k is not None:
#     sampling_params.top_k = top_k

# Example 1:  
# Available modalities: T1, T2, SWI, FLAIR  
# Findings: hippocampal atrophy. No microhemorrhage(s). Moderate white matter hyperintensities. No Lacunar infarct(s). 
# Output:  
# T1:
#     - hippocampal atrophy.  
# FLAIR: 
#     - Moderate white matter hyperintensities.
# T2,FLAIR:
#     - No Lacunar infarct(s).
# SWI: 
#     - No microhemorrhage(s).

# Example 2:  
# Available modalities: T1, SWI
# Findings: No hippocampal atrophy. No microbleeds. Mild ventricular enlargement.  
# Output:  
# T1: 
#     - No hippocampal atrophy.
#     - Mild ventricular enlargement.
# SWI:
#     - No microbleeds.
# If findings cannot be mapped to any available modality, list them at the end under "Unmapped findings". 

# prompt = """
# Use the following hints as guidance for matching findings to modalities or combinations of modalities:

# # T1: anatomy, atrophy, structural features, frontal or temporal anterior atrophy, cortical and subcortical atrophy  
# # T1ce: enhancement of lesions, tumors, inflammation, blood-brain barrier breakdown  
# # T2: edema, parenchymal changes, cysts  
# # FLAIR: white matter hyperintensities, MS plaques, small infarcts  
# # SWI: microbleeds, calcifications, iron, hemorrhage  
# # DWI: acute infarcts, restricted diffusion, cytotoxic edema  
# # DTI: white matter tract integrity, fractional anisotropy, degeneration
# # Lacunar infarcts require both T2 and FLAIR for detection
# # White matter hyperintensities (WMH) require both T1 and FLAIR for confident exclusion (ruling out)
# # Macrohemorrhage(s) require both T2 and SWI for detection
# # Microhemorrhage(s) may require FLAIR to rule out WMH mimics
# # Cystic infarction requires both T1 and T2 for detection
# # Frontal or anterior temporal atrophy for FTLD requires both T1 and DTI for confident exclusion (ruling out)

# If a finding needs another modality for confident exclusion, list it under the available modality/modalities and mention the other required modality that is missing. If findings cannot be mapped to any available modality, list them at the end under "Unmapped findings".

# Example:  
# Available modalities: T1, T2, SWI, FLAIR  
# Findings: hippocampal atrophy. No microhemorrhage(s). Moderate white matter hyperintensities. No Lacunar infarct(s). 
# Output:  
# T1:
#     - hippocampal atrophy.  
# FLAIR: 
#     - Moderate white matter hyperintensities.
# T2,FLAIR:
#     - No Lacunar infarct(s).
# SWI: 
#     - No microhemorrhage(s).

# Now process the following input:  
# Available modalities: {}  
# Findings: {}
# """


nacc_variable_definitions = {
    'CVDIMAG1': 'Single strategic infarct',
    'CVDIMAG2': 'Multiple infarcts',
    'HIPPATR': 'Hippocampal atrophy',
    'IMAGLAC': 'Lacunar infarct(s)',
    'IMAGMACH': 'Macrohemorrhage(s)',
    'IMAGMICH': 'Microhemorrhage(s)',
    'IMAGEWMH': 'Extensive white-matter hyperintensity',
    'INFNETW': 'Cystic infarction in cognitive network(s)',
    'INFWMH': 'Combined infarction, extensive WMH, and executive impairment',
    'STKIMAG': 'Stroke confirmed by neuroimaging',
    'MRFTLD': 'Frontal/anterior temporal atrophy (FTLD)'
}


def get_nacc_prompt(row, naccdict, imagev_cols, modalities):
    metadata_section = "\n".join([
        f"{k}: {naccdict[k]['Values'][str(int(row[k]))] if not pd.isna(row[k]) else 'Not available'} ({nacc_variable_definitions[k]})"
        for k in imagev_cols
    ])
    if len(modalities) > 1:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a radiologist generating findings sections of MRI reports. "
                    "Unfortunately, you do not have access to the images, but you are provided with the name of MRI modalities available. You describe only what is visually observable in those modalities. "
                    "You do not speculate, interpret, or refer to metadata, forms, or patient context. "
                    "Your responses are concise, anatomical, and strictly focused on radiological findings. "
                    "Answer responsibly, avoiding overconfidence, and do not provide medical advice or diagnostic information."
                )
            },
            {
                "role": "user",
                "content": (
                    "You are provided with structured metadata from several MRI scans for one patient along with the names of the available MRI modalities. Generate a single paragraph "
                "of radiological *findings* that describes only what is visible in the scan(s).\n\n"
                "**Instructions:**\n"
                "- Do NOT include impressions, interpretations, or diagnostic suggestions.\n"
                "- Do NOT mention variable names, codes, or metadata fields.\n"
                "- Do NOT say 'the subject', 'the patient exhibits', 'suggesting', 'suggestive of', 'indicative of', 'may reflect', 'could be', or similar.\n"
                "- Do NOT mention modalities that are not available.\n"
                "- DO use anatomical and radiological language.\n"
                "- DO describe visible presence or absence of relevant findings.\n\n"
                # "Use the following hints as guidance for attributing findings to modalities. Ignore if the modality is not available:\n"
                # "# T1: anatomy, atrophy, structural features, frontal or temporal anterior atrophy\n"  
                # "# T1ce: enhancement of lesions, tumors, inflammation, blood-brain barrier breakdown\n"  
                # "# T2: edema, inflammation, lesions, cysts\n"  
                # "# FLAIR: white matter hyperintensities, small infarcts\n"
                # "# SWI: microbleeds, calcifications, iron, hemorrhage\n"  
                # "# DWI: acute infarcts, restricted diffusion, cytotoxic edema\n"
                # "# DTI: white matter tract integrity, fractional anisotropy, degeneration\n\n"
                
                # f"Available modalities: {', '.join(available_modalities)}\n"
                "**Imaging Metadata:**\n"
                f"{metadata_section}\n"
                # f"Other imaging evidence: {row['CVDIMAGX']}\n\n"
                # "Use this **Variable Dictionary** to decode the values of the categorical variables provided above:\n"
                # f"{naccdict[k] for k in imagev_cols}\n\n"
                "Now write a paragraph of imaging *findings* using these variables only."
                )
            }
        ]
    elif modalities == ['T1']:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a radiologist generating findings sections of MRI reports."
                    "You describe only what is visually observable in a T1-weighted MRI. "
                    "You do not speculate, interpret, or refer to patient context. "
                    "Your responses are concise, anatomical, and strictly focused on radiological findings. "
                    "Answer responsibly, avoiding overconfidence, and do not provide medical advice or diagnostic information."
                )
            },
            {
                "role": "user",
                "content": (
                    "You are provided with structured metadata from a patient case with only T1-weighted imaging available. Combine these information into a single paragraph.\n\n"
                "**Instructions:**\n"
                "- Do NOT include impressions, interpretations, or diagnostic suggestions.\n"
                "- Do NOT mention variable names, codes, or metadata fields.\n"
                "- Do NOT say 'the subject', 'the patient exhibits', 'suggesting', 'indicating', 'suggestive of', 'indicative of', 'may reflect', 'could be', or similar.\n"
                "- DO use anatomical and radiological language.\n"
                "- DO describe visible presence or absence of relevant findings.\n\n"
                
                "**Imaging Metadata:**\n"
                f"{metadata_section}\n"
                # f"Other imaging evidence: {row['CVDIMAGX']}\n\n"
                # "Use this **Variable Dictionary** to decode the values of the categorical variables provided above:\n"
                # f"{naccdict[k] for k in imagev_cols}\n\n"
                "Now write a paragraph of imaging findings using these variables ONLY."
                )
            }
        ]
    return messages


def generate_nacc_imgfindings(readpath, savepath):
    df = pd.read_csv(readpath)
    naccdict = json.load(open("/projectnb/vkolagrp/datasets/NACC/data_dictionaries/NACC_dictionary.json"))
    imagev_cols = ['CVDIMAG1', 'CVDIMAG2', 'HIPPATR', 'IMAGLAC', 'IMAGMACH', 'IMAGMICH', 'IMAGEWMH', 'INFNETW', 'INFWMH', 'STKIMAG', 'MRFTLD']
    ### T1 only
    # imagev_cols = ['HIPPATR', 'MRFTLD']
    modalities = ["T1", "T2", "FLAIR", "SWI", "DWI"]

    prompts = []
    if not 'findings' in list(df.columns):
        df['findings'] = np.nan
    for idx, row in df.iterrows():
        if row['filenames'] == '{}':
            continue
        if not pd.isna(row['findings']):
            continue
        ic(idx, row['findings'], pd.isna(row['findings']), any(row[imagev_cols] == 0) or any(row[imagev_cols] == 1) or (not pd.isna(row['CVDIMAGX']) and row['CVDIMAGX'] != ""))
        # include all negative findings.
        if not (any(row[imagev_cols] == 0) or any(row[imagev_cols] == 1) or (not pd.isna(row['CVDIMAGX']) and row['CVDIMAGX'] != "")):
            continue
    
        messages = get_nacc_prompt(row, naccdict, imagev_cols, modalities)
        prompts.append((idx, messages))
        

        if idx % 1 == 0 or idx == len(df) - 1:
            input_ids = tokenizer.apply_chat_template(
                [msg for _, msg in prompts],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=32768,
                # tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
                continue_final_message=False
            )

            ic(len(input_ids))
            input_ids = input_ids.to(model.device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()
            prompt_lens = attention_mask.sum(dim=1)
            # conduct text completion
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=1024,
                    do_sample=True,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )
                
                
            trimmed = []
            for seq, plen in zip(generated_ids, prompt_lens.tolist()):
                trimmed.append(seq[plen:])

            pad_id = tokenizer.pad_token_id
            max_len = max(t.numel() for t in trimmed) if trimmed else 0
            if max_len == 0:
                trimmed_ids = generated_ids
            else:
                trimmed_ids = torch.full((len(trimmed), max_len), pad_id, dtype=torch.long, device=device)
                for i, t in enumerate(trimmed):
                    if t.numel() > 0:
                        trimmed_ids[i, :t.numel()] = t

            # Decode ONLY the generated text (no special tokens)
            responses = tokenizer.batch_decode(trimmed_ids, skip_special_tokens=True)
            ic(len(responses))
            # Write results back to your DataFrame (match by row key)
            for (row_key, _), content in zip(prompts, responses):
                content = content.strip()
                print("row:", row_key)
                print("content:", content)
                df.at[row_key, "findings"] = content
            
            prompts = []
                
            
            df.to_csv(savepath, index=False)
            print("Saved to file")


def get_adni_prompt(row):
    vardict = {
        'CVA.NUMBER': 'Number of the analyzed cerebrovascular accident. 0 means no CVAs were detected. Numbers above 0 indicate the index of the corresponding CVA.',
        'CVA.TYPE': 'Type of cerebrovascular accident. Possible values are hemorrhage, thrombosis, or unanalyzable.',
        'SIZE': 'Size of cerebrovascular accident. Possible values: SMALL, MICRO, LARGE.',
        'SIDE': 'Indicates which side of the brain (left or right) the CVA is located in.',
        'CVA.LOCATION': 'The anatomical location of the CVA.',
    }
    varsdef = "\n".join([f"- {k}: {v}" for k,v in vardict.items()])
    varvals = {
        k: ast.literal_eval(row[k]) for k in vardict.keys()
    } 

    metadata_section = "\n".join([
        f"CVA number: {varvals['CVA.NUMBER'][i]}\n"
        f"CVA type: {varvals['CVA.TYPE'][i]}\nSize: {varvals['SIZE'][i]}\n"
        f"Anatomical location: {varvals['SIDE'][i]} {varvals['CVA.LOCATION']}\n"
        for i in range(len(varvals['CVA.NUMBER']))]
    )
    print("metadata: ", metadata_section)

    messages = [
            {
                "role": "system",
                "content": (
                    "You are a radiologist assistant generating findings."
                    "You do not speculate, interpret, or refer to metadata, forms, or patient context. "
                    "Your responses are concise, anatomical, and strictly focused on radiological findings. "
                    "Answer responsibly, avoiding overconfidence, and do not provide medical advice or diagnostic information."
                )
            },
            {
                "role": "user",
                "content": (
                    "You are provided with structured metadata from a cerebrovascular accident (CVA) assessment for one patient. The patient might have zero, one, or more CVAs detected."
                    "Convert the variables and their values to full-prose text in the form of a 1-3 sentence image caption.\n\n"
                    "**Instructions:**\n"
                    "- Do NOT include impressions, interpretations, or diagnostic suggestions.\n"
                    "- Do NOT say 'the subject', 'the patient exhibits', 'suggesting', 'suggestive of', 'indicative of', 'may reflect', 'could be', or similar.\n"
                    "- DO use anatomical language.\n"
                    "- DO describe visible presence or absence of relevant findings.\n\n"
                    "**Variable definitions:**\n"
                    f"{varsdef}\n\n"
                    "**Metadata:**\n"
                    f"{metadata_section}\n\n"
                    "Now write a full-prose caption using these variables and their definitions."
                )
            }
        ]
    return messages
    

def generate_adni_imgfindings(readpath, savepath):
    df = pd.read_csv(readpath)
    prompts = []
    if not 'findings' in list(df.columns):
        df['findings'] = np.nan
    for idx, row in df.iterrows():
        if row['filenames'] == '{}':
            continue
        if not pd.isna(row['findings']):
            continue

    for idx, row in df.iterrows():
        imgfile = row['IMGFILE']

        messages = get_adni_prompt(row)
        prompts.append((idx, messages))

        if idx % 1 == 0 or idx == len(df) - 1:
            input_ids = tokenizer.apply_chat_template(
                [msg for _, msg in prompts],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=32768,
                # tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
                continue_final_message=False
            )

            ic(len(input_ids))
            input_ids = input_ids.to(model.device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()
            prompt_lens = attention_mask.sum(dim=1)
            # conduct text completion
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=1024,
                    do_sample=True,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )
                
                
            trimmed = []
            for seq, plen in zip(generated_ids, prompt_lens.tolist()):
                trimmed.append(seq[plen:])

            pad_id = tokenizer.pad_token_id
            max_len = max(t.numel() for t in trimmed) if trimmed else 0
            if max_len == 0:
                trimmed_ids = generated_ids
            else:
                trimmed_ids = torch.full((len(trimmed), max_len), pad_id, dtype=torch.long, device=device)
                for i, t in enumerate(trimmed):
                    if t.numel() > 0:
                        trimmed_ids[i, :t.numel()] = t

            # Decode ONLY the generated text (no special tokens)
            responses = tokenizer.batch_decode(trimmed_ids, skip_special_tokens=True)
            ic(len(responses))
            # Write results back to your DataFrame (match by row key)
            for (row_key, _), content in zip(prompts, responses):
                content = content.strip()
                print("row:", row_key)
                print("content:", content)
                df.at[row_key, "findings"] = content
            
            prompts = []
                
            
            df.to_csv(savepath, index=False)
            print("Saved to file")


    



if __name__ == '__main__':
    # readpath = "./investigator_mri_ftldlbd_nacc70_fnames_allvisits_MRIFINDINGS.csv"
    # savepath = "./investigator_mri_ftldlbd_nacc70_fnames_allvisits_MRIFINDINGS.csv"

    # generate_nacc_imgfindings(readpath, savepath)

    readpath = "./ADNI_newmatch_infarcts_visits.csv"
    savepath = "./ADNI_newmatch_infarcts_visits_FINDINGS.csv"
    generate_adni_imgfindings(readpath, savepath)

