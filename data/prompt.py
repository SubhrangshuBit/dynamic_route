import os
import json
import numpy as np
import pandas as pd



prompt_with_context ="""
    Example 1:  
    Available modalities: T1, T2, SWI, FLAIR  
    Findings: hippocampal atrophy. No microhemorrhage(s). Moderate white matter hyperintensities. No Lacunar infarct(s). 
    Output:  
    T1:
        - hippocampal atrophy.  
    FLAIR: 
        - Moderate white matter hyperintensities.
    T2,FLAIR:
        - No Lacunar infarct(s).
    SWI: 
        - No microhemorrhage(s).

    Example 2:  
    Available modalities: T1, SWI
    Findings: No hippocampal atrophy. No microbleeds. Mild ventricular enlargement.  
    Output:  
    T1: 
        - No hippocampal atrophy.
        - Mild ventricular enlargement.
    SWI:
        - No microbleeds.
    If findings cannot be mapped to any available modality, list them at the end under "Unmapped findings".

    Use the following hints as guidance for matching findings to modalities or combinations of modalities:
    T1: anatomy, atrophy, structural features, frontal or temporal anterior atrophy, cortical and subcortical atrophy  
    T1ce: enhancement of lesions, tumors, inflammation, blood-brain barrier breakdown  
    T2: edema, parenchymal changes, cysts  
    FLAIR: white matter hyperintensities, MS plaques, small infarcts  
    SWI: microbleeds, calcifications, iron, hemorrhage  
    DWI: acute infarcts, restricted diffusion, cytotoxic edema  
    DTI: white matter tract integrity, fractional anisotropy, degeneration
    Lacunar infarcts require both T2 and FLAIR for detection
    White matter hyperintensities (WMH) require both T1 and FLAIR for confident exclusion (ruling out)
    Macrohemorrhage(s) require both T2 and SWI for detection
    Microhemorrhage(s) may require FLAIR to rule out WMH mimics
    Cystic infarction requires both T1 and T2 for detection
    Frontal or anterior temporal atrophy for FTLD requires both T1 and DTI for confident exclusion (ruling out)

    If a finding needs another modality for confident exclusion, list it under the available modality/modalities and mention the other required modality that is missing. If findings cannot be mapped to any available modality, list them at the end under "Unmapped findings".

    Example:  
    Available modalities: T1, T2, SWI, FLAIR  
    Findings: hippocampal atrophy. No microhemorrhage(s). Moderate white matter hyperintensities. No Lacunar infarct(s). 
    Output:  
    T1:
        - hippocampal atrophy.  
    FLAIR: 
        - Moderate white matter hyperintensities.
    T2,FLAIR:
        - No Lacunar infarct(s).
    SWI: 
        - No microhemorrhage(s).

    Now process the following input:  
    Available modalities: {}  
    Findings: {}
    """

prompt = """
    You are a radiologist reviewing an MRI scan. You are provided with an MRI indicative of the presence or absence of certain findings. Based on this generate a radiological *findings* paragraph that strictly reflects what would be visually observable in the MRI.

    **Instructions:**
    DO NOT:
    - Include impressions, clinical interpretations, or diagnostic suggestions.
    - Use terms like "suggestive of", "often observed", "consistent with", or "may reflect".
    - Mention what is not assessed or not available.

    DO:
    - Use objective, anatomical, and image-based language.
    - Describe only what is visibly present or absent in the image.

    **Imaging data:**
    Here is the structured MRI:
    {}

    Now, based on the above definitions and values, write a single paragraph describing only the visual *findings* seen on the MRI scan.
    """

def get_prompt(modalities):
    if len(modalities) > 1:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a radiologist generating findings sections of MRI reports. "
                    "You have access to the different MRI modalities available. You describe only what is visually observable in those modalities. "
                    "Your responses are concise, anatomical, and strictly focused on radiological findings. "
                    "Answer responsibly, avoiding overconfidence, and do not provide medical advice or diagnostic information."
                )
            },
            {
                "role": "user",
                "content": (
                    "You are provided with several MRI scans for one patient. Generate a single paragraph "
                "of radiological *findings* that describes only what is visible in the scan(s).\n\n"
                "**Instructions:**\n"
                "- Do NOT include impressions, interpretations, or diagnostic suggestions.\n"
                "- Do NOT mention variable names, codes, or metadata fields.\n"
                "- Do NOT say 'the subject', 'the patient exhibits', 'suggesting', 'suggestive of', 'indicative of', 'may reflect', 'could be', or similar.\n"
                "- Do NOT mention modalities that are not available.\n"
                "- DO use anatomical and radiological language.\n"
                "- DO describe visible presence or absence of relevant findings.\n\n"
                "Use the following hints as guidance for attributing findings to modalities. Ignore if the modality is not available:\n"
                "# T1: anatomy, atrophy, structural features, frontal or temporal anterior atrophy\n"  
                "# T1ce: enhancement of lesions, tumors, inflammation, blood-brain barrier breakdown\n"  
                "# T2: edema, inflammation, lesions, cysts\n"  
                "# FLAIR: white matter hyperintensities, small infarcts\n"
                "# SWI: microbleeds, calcifications, iron, hemorrhage\n"  
                "# DWI: acute infarcts, restricted diffusion, cytotoxic edema\n"
                "# DTI: white matter tract integrity, fractional anisotropy, degeneration\n\n"
                
                f"Available modalities: {', '.join(available_modalities)}\n"
                "**Imaging Data:**\n"
                #TODO: f"{metadata_section}\n"
                # f"Other imaging evidence: {row['CVDIMAGX']}\n\n"
                # "Use this **Variable Dictionary** to decode the values of the categorical variables provided above:\n"
                # f"{naccdict[k] for k in imagev_cols}\n\n"
                "Now write a paragraph of imaging *findings*."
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
                    "You are provided with an T1-weighted MRI for a patient.\n\n"
                "**Instructions:**\n"
                "- Do NOT include impressions, interpretations, or diagnostic suggestions.\n"
                "- Do NOT mention variable names, codes, or metadata fields.\n"
                "- Do NOT say 'the subject', 'the patient exhibits', 'suggesting', 'indicating', 'suggestive of', 'indicative of', 'may reflect', 'could be', or similar.\n"
                "- DO use anatomical and radiological language.\n"
                "- DO describe visible presence or absence of relevant findings.\n\n"
                
                "Now write a paragraph of imaging findings.\n"
                )
            }
        ]

    return messages
