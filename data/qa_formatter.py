"""
Utility functions to format QA pairs for different instruction tuning frameworks.
"""

import json
import pandas as pd
from typing import List, Dict, Any
try:
    from .generate_qa_pairs import generate_qa_dataset, nacc_variable_definitions
except ImportError:
    from generate_qa_pairs import generate_qa_dataset, nacc_variable_definitions

def generate_qa_pairs_from_dataframe(df: pd.DataFrame, imagev_cols: List[str], 
                                   max_pairs_per_variable: int = 1) -> pd.DataFrame:
    """
    Generate QA pairs from a NACC dataframe using the comprehensive generator.
    
    Args:
        df: DataFrame with NACC data
        imagev_cols: List of imaging evidence column names
        max_pairs_per_variable: Maximum QA pairs to generate per variable per row
    
    Returns:
        DataFrame with QA pairs
    """
    return generate_qa_dataset(df, imagev_cols, max_pairs_per_variable)

def format_for_alpaca(qa_df: pd.DataFrame) -> List[Dict[str, str]]:
    """Convert QA pairs to Alpaca format."""
    alpaca_data = []
    
    for _, row in qa_df.iterrows():
        # Format the question with options for MCQ
        question_with_options = f"{row['question']}\n\nOptions:\n{row['options']}\n\nCorrect Answer: {row['correct_answer']}"
        
        alpaca_data.append({
            "instruction": question_with_options,
            "input": str(row["context"]),
            "output": row['explanation']
        })
    
    return alpaca_data

def format_for_chat(qa_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert QA pairs to chat format."""
    chat_data = []
    
    for _, row in qa_df.iterrows():
        # Format the question with options for MCQ
        question_with_options = f"{row['question']}\n\nOptions:\n{row['options']}"
        
        chat_data.append({
            "messages": [
                {"role": "user", "content": question_with_options},
                {"role": "assistant", "content": f"Correct Answer: {row['correct_answer']}\n\nExplanation: {row['explanation']}"}
            ]
        })
    
    return chat_data

def format_for_simple_qa(qa_df: pd.DataFrame) -> List[Dict[str, str]]:
    """Convert QA pairs to simple Q&A format."""
    simple_data = []
    
    for _, row in qa_df.iterrows():
        # Format the question with options for MCQ
        question_with_options = f"{row['question']}\n\nOptions:\n{row['options']}"
        
        simple_data.append({
            "question": question_with_options,
            "answer": f"Correct Answer: {row['correct_answer']}\n\nExplanation: {row['explanation']}"
        })
    
    return simple_data

def format_for_medical_qa(qa_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert QA pairs to medical-specific format with metadata."""
    medical_data = []
    
    for _, row in qa_df.iterrows():
        # Format the question with options for MCQ
        question_with_options = f"{row['question']}\n\nOptions:\n{row['options']}"
        
        medical_data.append({
            "question": question_with_options,
            "answer": f"Correct Answer: {row['correct_answer']}\n\nExplanation: {row['explanation']}",
            "metadata": {
                "variable": row['variable'],
                "variable_definition": row['variable_definition'],
                "value": row['value'],
                "value_meaning": row['value_meaning'],
                "naccid": row['naccid'],
                "context": row['context'],
                "race": row.get('race', ''),
                "dataset": row['dataset'],
                "image": row['image']
            }
        })
    
    return medical_data

def save_formatted_data(qa_df: pd.DataFrame, output_dir: str = "dataset/nacc/") -> None:
    """Save QA pairs in multiple formats."""
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)  
    
    # Alpaca format
    alpaca_data = format_for_alpaca(qa_df)
    with open(f"{output_dir}/nacc_qa_alpaca.json", 'w') as f:
        json.dump(alpaca_data, f, indent=2)
    print(f"Saved {len(alpaca_data)} QA pairs in Alpaca format to {output_dir}/nacc_qa_alpaca.json")
    
    # Chat format
    chat_data = format_for_chat(qa_df)
    with open(f"{output_dir}/nacc_qa_chat.json", 'w') as f:
        json.dump(chat_data, f, indent=2)
    print(f"Saved {len(chat_data)} QA pairs in Chat format to {output_dir}/nacc_qa_chat.json")
    
    # Simple Q&A format
    simple_data = format_for_simple_qa(qa_df)
    with open(f"{output_dir}/nacc_qa_simple.json", 'w') as f:
        json.dump(simple_data, f, indent=2)
    print(f"Saved {len(simple_data)} QA pairs in Simple Q&A format to {output_dir}/nacc_qa_simple.json")
    
    # Medical Q&A format with metadata
    medical_data = format_for_medical_qa(qa_df)
    with open(f"{output_dir}/nacc_qa_medical.json", 'w') as f:
        json.dump(medical_data, f, indent=2)
    print(f"Saved {len(medical_data)} QA pairs in Medical Q&A format to {output_dir}/nacc_qa_medical.json")
    
    # Also save as CSV for easy inspection
    qa_df.to_csv(f"{output_dir}/nacc_mcq_pairs.csv", index=False)
    print(f"Saved {len(qa_df)} MCQ pairs as CSV to {output_dir}/nacc_mcq_pairs.csv")

def create_instruction_tuning_dataset(qa_df: pd.DataFrame, 
                                    format_type: str = "alpaca",
                                    output_path: str = None) -> str:
    """
    Create an instruction tuning dataset in the specified format.
    
    Args:
        qa_df: DataFrame with QA pairs
        format_type: One of 'alpaca', 'chat', 'simple', 'medical'
        output_path: Path to save the formatted data
    
    Returns:
        Path to the saved file
    """
    if format_type == "alpaca":
        data = format_for_alpaca(qa_df)
    elif format_type == "chat":
        data = format_for_chat(qa_df)
    elif format_type == "simple":
        data = format_for_simple_qa(qa_df)
    elif format_type == "medical":
        data = format_for_medical_qa(qa_df)
    else:
        raise ValueError(f"Unknown format type: {format_type}")
    
    if output_path is None:
        output_path = f"dataset/nacc/nacc_qa_{format_type}.json"
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved {len(data)} QA pairs in {format_type} format to {output_path}")
    return output_path

def generate_and_format_qa_pairs(df: pd.DataFrame, imagev_cols: List[str], 
                                output_dir: str = "dataset/nacc/",
                                max_pairs_per_variable: int = 1) -> pd.DataFrame:
    """
    Generate QA pairs from NACC data and save in multiple formats.
    
    Args:
        df: DataFrame with NACC data
        imagev_cols: List of imaging evidence column names
        output_dir: Directory to save formatted files
        max_pairs_per_variable: Maximum QA pairs to generate per variable per row
    
    Returns:
        DataFrame with generated QA pairs
    """
    print("Generating QA pairs from NACC data...")
    qa_df = generate_qa_pairs_from_dataframe(df, imagev_cols, max_pairs_per_variable)
    
    print(f"Generated {len(qa_df)} QA pairs")
    print(f"Variables covered: {qa_df['variable'].nunique()}")
    print(f"Unique NACCIDs: {qa_df['naccid'].nunique()}")
    
    # Save in multiple formats
    save_formatted_data(qa_df, output_dir)
    
    return qa_df

# Example usage
if __name__ == "__main__":
    import yaml
    
    # Load NACC configuration and data
    nacc_config = yaml.load(open("configs/dataset/nacc.yaml"), Loader=yaml.SafeLoader)
    demographics_cols = nacc_config["cfg"]["context"]
    imagev_cols = nacc_config["cfg"]["labels"]
    
    # Load data
    df = pd.read_csv(nacc_config["cfg"]["train_path"], low_memory=False, 
                    usecols=["NACCID", "filenames"] + demographics_cols + imagev_cols)
    
    print(f"Loaded {len(df)} rows from NACC dataset")
    
    # Generate and format QA pairs
    qa_df = generate_and_format_qa_pairs(df, imagev_cols, max_pairs_per_variable=2)
    
    # Create specific format example
    create_instruction_tuning_dataset(qa_df, "medical")
