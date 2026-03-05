import yaml
import random
import pandas as pd
from typing import Dict, List, Any

# NACC variable definitions from generate_imagefindings.py
nacc_variable_definitions = {
    'CVDIMAG1': 'Single strategic infarct',
    'CVDIMAG2': 'Multiple infarcts',
    'HIPPATR': 'Hippocampal atrophy',
    'IMAGLAC': 'Lacunar infarct(s)',
    'IMAGMACH': 'Macrohemorrhage(s)',
    'IMAGMICH': 'Microhemorrhage(s)',
    'IMAGEWMH': 'Extensive white-matter hyperintensity',
    'INFNETW': 'Cystic infarction in cognitive network(s)',
    'INFWMH': 'Combined infarction, extensive white-matter hyperintensity, and executive impairment',
    'STKIMAG': 'Stroke confirmed by neuroimaging',
    'MRFTLD': 'Frontal or anterior temporal atrophy for frontotemporal lobar degeneration'
}

# Value mappings from NACC dictionary
nacc_context_mappings = {
    "SEX": {
        "1": "Male",
        "2": "Female"
    },
    "RACE": {
        "1": "White",
        "2": "Black or African American",
        "3": "American Indian or Alaska Native",
        "4": "Native Hawaiian or Other Pacific Islander",
        "5": "Asian",
        "50": "Other (specify)",
        "99": "Unknown"
    }

}

# Value mappings from NACC dictionary
nacc_value_mappings = {
    'CVDIMAG1': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Not applicable',
        '-4': 'Not available'
    },
    'CVDIMAG2': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Not applicable',
        '-4': 'Not available'
    },
    'HIPPATR': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    },
    'IMAGLAC': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    },
    'IMAGMACH': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    },
    'IMAGMICH': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    },
    'IMAGEWMH': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    },
    'INFNETW': {
        '0': 'No',
        '1': 'Yes',
        '9': 'Unknown, no relevant imaging data available',
        '-4': 'Not available'
    },
    'INFWMH': {
        '0': 'No',
        '1': 'Yes',
        '9': 'Unknown, no relevant imaging data available',
        '-4': 'Not available'
    },
    'STKIMAG': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Subject did not have a previous symptomatic stroke',
        '9': 'Unknown, no relevant imaging data available',
        '-4': 'Not available'
    },
    'MRFTLD': {
        '0': 'No',
        '1': 'Yes',
        '8': 'Unknown/not assessed',
        '-4': 'Not available'
    }
}

def generate_question_templates() -> Dict[str, List[str]]:
    """Generate question templates for each imaging finding."""
    return {
        'CVDIMAG1': [
            "Is there evidence of a single strategic infarct on MR imaging?",
            "Does MR imaging show the presence of a single strategic infarct?",
            "Is a single strategic infarct present in the provided scan(s)?",
            "Are there signs of a single strategic infarct on the scan(s)?",
            "Can a single strategic infarct be identified on the imaging?"
        ],
        'CVDIMAG2': [
            "Is there evidence of multiple infarcts on MR imaging?",
            "Does the imaging show the presence of multiple infarcts?",
            "Are multiple infarcts present in the provided scan(s)?",
            "Does the provided scan(s) reveal multiple infarcts?",
            "Can multiple infarcts be detected on the imaging?"
        ],
        'HIPPATR': [
            "Is there evidence of hippocampal atrophy on MR imaging?",
            "Does the imaging show hippocampal atrophy?",
            "Is hippocampal atrophy visible on imaging?",
            "Are there signs of hippocampal atrophy on the provided scan(s)?",
            "Does the hippocampus appear atrophied on MRI?"
        ],
        'IMAGLAC': [
            "Are there lacunar infarcts visible on MR imaging?",
            "Does the imaging show evidence of lacunar infarcts?",
            "Are lacunar infarcts present in the imaging?",
            "Does the scan(s) reveal lacunar infarcts?",
            "Is there evidence of small vessel disease with lacunar infarcts?"
        ],
        'IMAGMACH': [
            "Are there macrohemorrhages visible on MR imaging?",
            "Does the imaging show evidence of macrohemorrhages?",
            "Are macrohemorrhages present in the imaging?",
            "Does the scan(s) reveal macrohemorrhages?",
            "Is there evidence of large hemorrhages on MRI?"
        ],
        'IMAGMICH': [
            "Are there microhemorrhages visible on MR imaging?",
            "Does the imaging show evidence of microhemorrhages?",
            "Are microhemorrhages present in the imaging?",
            "Does the scan(s) reveal microhemorrhages?",
            "Is there evidence of small hemorrhages on MRI?"
        ],
        'IMAGEWMH': [
            "Is there extensive white matter hyperintensity on the imaging?",
            "Does the imaging show extensive white matter hyperintensity?",
            "Are there extensive white matter hyperintensities visible?",
            "Does the scan(s) reveal extensive white matter hyperintensity?",
            "Is there evidence of extensive white matter hyperintensities on the imaging?"
        ],
        'INFNETW': [
            "Is there evidence of cystic infarction(s) in cognitive networks on the imaging?",
            "Does the MR imaging show cystic infarction(s) in cognitive networks?",
            "Are there cystic infarction(s) in cognitive networks visible on the imaging?",
            "Does the scan(s) reveal cystic infarction(s) in cognitive networks?",
            "Is there evidence of cystic infarction(s) in cognitive networks on MRI?"
        ],
        'INFWMH': [
            "Is there evidence of combined infarction, extensive WMH, and executive impairment on the imaging?",
            "Does MRI show combined infarction, extensive WMH, and executive impairment?",
            "Are there signs of combined infarction, extensive WMH, and executive impairment?",
            "Does the scan(s) reveal combined infarction, extensive WMH, and executive impairment?",
            "Is there evidence of the combined infarction, extensive WMH, and executive impairment on MRI?"
        ],
        'STKIMAG': [
            "Is stroke confirmed by neuroimaging?",
            "Does the imaging confirm the presence of a stroke?",
            "Is there neuroimaging evidence of stroke?",
            "Does the scan(s) confirm a stroke?",
            "Are there signs of stroke visible on MRI?"
        ],
        'MRFTLD': [
            "Is there structural imaging evidence of frontal or anterior temporal atrophy?",
            "Does the imaging show frontal or anterior temporal atrophy (FTLD)?",
            "Is there evidence of frontal or anterior temporal atrophy on the imaging?",
            "Does the scan(s) reveal frontal or anterior temporal atrophy?",
            "Are there signs of atrophy in the frontal or anterior temporal lobes on MRI?"
        ]
    }

def _create_mcq_template(question: str, finding_name: str, value: str) -> Dict[str, str]:
    """Create a single MCQ template for a given question, finding name, and value."""
    # Generate options based on the finding name
    yes_option = f"Yes"
    no_option = f"No"
    not_available_option = f"Unknown, no relevant imaging data available"
    
    # Special case for stroke - include 4 options with special C option
    if finding_name == "stroke":
        not_applicable_option = "No previous symptomatic stroke"
        options = {
            'A': yes_option,
            'B': no_option,
            'C': not_applicable_option,
            'D': not_available_option
        }
    else:
        # For other variables, use 3 options
        options = {
            'A': yes_option,
            'B': no_option,
            'C': not_available_option
        }
    
    # Determine correct answer and explanation based on value
    if value == '0':
        correct_answer = 'B'
        explanation = f"No"
    elif value == '1':
        correct_answer = 'A'
        explanation = f"Yes"
    elif value == '8':
        # For STKIMAG, 8 maps to C (No previous symptomatic stroke)
        if finding_name == "stroke":
            correct_answer = 'C'
            explanation = not_applicable_option
        else:
            # This should not happen since we exclude '8' for non-STKIMAG variables
            raise ValueError(f"Value '8' not allowed for {finding_name}")
    elif value == '9':
        # For STKIMAG, 9 maps to D (Unknown, no relevant imaging data available)
        if finding_name == "stroke":
            correct_answer = 'D'
            explanation = not_available_option
        else:
            # For other variables, 9 maps to C (Unknown, no relevant imaging data available)
            correct_answer = 'C'
            explanation = not_available_option
    else:
        raise ValueError(f"Unsupported value: {value}")
    
    return {
        'question': question,
        'options': options,
        'correct_answer': correct_answer,
        'explanation': explanation
    }

def generate_mcq_templates(question_index: int = 0) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Generate MCQ templates for each value of each imaging finding."""
    
    question_templates = generate_question_templates()

    # Define questions and finding names for each variable
    variable_configs = {
        'CVDIMAG1': {
            'question': question_templates['CVDIMAG1'][question_index % len(question_templates['CVDIMAG1'])],
            'finding_name': "single strategic infarct"
        },
        'CVDIMAG2': {
            'question': question_templates['CVDIMAG2'][question_index % len(question_templates['CVDIMAG2'])],
            'finding_name': "multiple infarcts"
        },
        'HIPPATR': {
            'question': question_templates['HIPPATR'][question_index % len(question_templates['HIPPATR'])],
            'finding_name': "hippocampal atrophy"
        },
        'IMAGLAC': {
            'question': question_templates['IMAGLAC'][question_index % len(question_templates['IMAGLAC'])],
            'finding_name': "lacunar infarcts"
        },
        'IMAGMACH': {
            'question': question_templates['IMAGMACH'][question_index % len(question_templates['IMAGMACH'])],
            'finding_name': "macrohemorrhages"
        },
        'IMAGMICH': {
            'question': question_templates['IMAGMICH'][question_index % len(question_templates['IMAGMICH'])],
            'finding_name': "microhemorrhages"
        },
        'IMAGEWMH': {
            'question': question_templates['IMAGEWMH'][question_index % len(question_templates['IMAGEWMH'])],
            'finding_name': "extensive white matter hyperintensity"
        },
        'INFNETW': {
            'question': question_templates['INFNETW'][question_index % len(question_templates['INFNETW'])],
            'finding_name': "cystic infarction in cognitive networks"
        },
        'INFWMH': {
            'question': question_templates['INFWMH'][question_index % len(question_templates['INFWMH'])],
            'finding_name': "INFWMH pattern"
        },
        'STKIMAG': {
            'question': question_templates['STKIMAG'][question_index % len(question_templates['STKIMAG'])],
            'finding_name': "stroke"
        },
        'MRFTLD': {
            'question': question_templates['MRFTLD'][question_index % len(question_templates['MRFTLD'])],
            'finding_name': "frontal or anterior temporal atrophy for FTLD"
        }
    }
    
    # Generate templates for all variables and values
    templates = {}
    for var, config in variable_configs.items():
        templates[var] = {}
        # Special case for STKIMAG - include value '8' but exclude '-4'
        if var == 'STKIMAG':
            for value in ['0', '1', '8', '9']:
                templates[var][value] = _create_mcq_template(
                    config['question'], 
                    config['finding_name'], 
                    value
                )
        else:
            # For other variables, exclude '-4' and '8', only include '0', '1', '9'
            for value in ['0', '1', '9']:
                if value in nacc_value_mappings.get(var, {}).keys():
                    templates[var][value] = _create_mcq_template(
                        config['question'], 
                        config['finding_name'], 
                        value
                    )
                else:
                    continue
    
    return templates

def generate_mcq_pairs_for_row(row: pd.Series, imagev_cols: List[str], 
                              mcq_templates: Dict[str, Dict[str, Dict[str, str]]]) -> List[Dict[str, Any]]:
    """Generate MCQ pairs for a single row of data."""
    qa_pairs = []
    
    for col in imagev_cols:
        if col not in row or pd.isna(row[col]):
            continue
            
        value = str(int(row[col])) if not pd.isna(row[col]) else '-4'
        
        # Skip unknown/not assessed cases and not available cases
        # Special case: include value '8' for STKIMAG (no previous symptomatic stroke)
        # Exclude value '-4' for all variables
        # Exclude value '8' for all variables except STKIMAG
        if value == '-4':
            continue  # Skip value '-4' for all variables
        elif value == '8' and col != 'STKIMAG':
            continue  # Skip value '8' for all variables except STKIMAG
            
        # Skip if value is not in our mappings
        if value not in nacc_value_mappings.get(col, {}):
            continue
            
        # Get MCQ template for this variable and value
        if col not in mcq_templates or value not in mcq_templates[col]:
            continue
            
        mcq_data = mcq_templates[col][value]
        
        # Format options as a string
        options_text = "\n".join([f"({option}) {text}" for option, text in mcq_data['options'].items()])
        
        qa_pairs.append({
            'question': mcq_data['question'],
            'options': options_text,
            'correct_answer': mcq_data['correct_answer'],
            'explanation': mcq_data['explanation'],
            'variable': col,
            'variable_definition': nacc_variable_definitions[col],
            'value': value,
            'value_meaning': nacc_value_mappings[col][value],
            'naccid': row.get('NACCID', ''),
            'context': {
                'age': row.get('NACCAGE', ''),
                'sex': nacc_context_mappings['SEX'][str(row.get('SEX', ''))],
                'education': row.get('EDUC', ''),
                'race': nacc_context_mappings['RACE'][str(row.get('RACE', ''))]
            },
            'image': row.get('filenames', '')
        })
    
    return qa_pairs

def generate_qa_dataset(df: pd.DataFrame, imagev_cols: List[str], 
                       max_pairs_per_variable: int = 3, question_index: int = 0) -> pd.DataFrame:
    """Generate a complete MCQ dataset from the NACC dataframe."""
    mcq_templates = generate_mcq_templates(question_index)
    
    all_qa_pairs = []
    
    for idx, row in df.iterrows():
        # Skip rows with empty filenames
        if row.get('filenames', '') == '{}':
            continue
            
        qa_pairs = generate_mcq_pairs_for_row(row, imagev_cols, mcq_templates)
        random.shuffle(qa_pairs)

        # Limit pairs per variable to avoid too many similar questions
        variable_counts = {}
        filtered_pairs = []
        
        for pair in qa_pairs:
            var = pair['variable']
            if variable_counts.get(var, 0) < max_pairs_per_variable:
                filtered_pairs.append(pair)
                variable_counts[var] = variable_counts.get(var, 0) + 1
        
        all_qa_pairs.extend(filtered_pairs)
    
    # Convert to DataFrame
    qa_df = pd.DataFrame(all_qa_pairs)
    
    if not qa_df.empty:
        # Add metadata columns
        qa_df['dataset'] = 'NACC'
        qa_df['source'] = 'imaging_evidence'
        qa_df['generated_at'] = pd.Timestamp.now()
        
        # Reorder columns
        column_order = ['question', 'options', 'correct_answer', 'explanation', 'variable', 'variable_definition', 
                       'value', 'value_meaning', 'naccid', 'context', 'image', 
                       'dataset', 'source', 'generated_at']
        qa_df = qa_df[column_order]
    
    return qa_df

def main():
    """Main function to generate QA pairs from NACC data."""
    # Load configuration
    nacc_config = yaml.load(open("configs/dataset/nacc.yaml"), Loader=yaml.SafeLoader)
    demographics_cols = nacc_config["cfg"]["context"]
    imagev_cols = nacc_config["cfg"]["labels"]
    
    # Load data
    df = pd.read_csv(nacc_config["cfg"]["train_path"], low_memory=False, 
                    usecols=["NACCID", "findings", "filenames"] + demographics_cols + imagev_cols)
    
    print(f"Loaded {len(df)} rows from NACC dataset")
    print(f"Imaging evidence columns: {imagev_cols}")
    
    # Generate MCQ pairs
    q_index = 4
    qa_df = generate_qa_dataset(df, imagev_cols, max_pairs_per_variable=1, question_index=q_index)
    
    print(f"Generated {len(qa_df)} MCQ pairs")
    
    # Save results
    output_path = f"dataset/nacc/nacc_mcq_pairs_{q_index}.csv"
    qa_df.to_csv(output_path, index=False)
    print(f"Saved MCQ pairs to {output_path}")
    
    # Display sample
    print("\nSample MCQ pairs:")
    print(qa_df[['question', 'options', 'correct_answer', 'variable']].head(5))
    
    # Statistics
    print(f"\nStatistics:")
    print(f"Total MCQ pairs: {len(qa_df)}")
    print(f"Unique variables: {qa_df['variable'].nunique()}")
    print(f"Variable distribution:")
    print(qa_df['variable'].value_counts())

if __name__ == "__main__":
    main()
