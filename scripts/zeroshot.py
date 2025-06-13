from dataset import *
from biomedclip import *

import numpy as np
import torch
import matplotlib.pyplot as plt
import argparse
parser = argparse.ArgumentParser(description="Zero-shot learning with BiomedCLIP")

def top_k_accuracy(ground_truth, predictions, k):
    """
    Calculate the percentage of predictions where the true label appears 
    in the top-k highest confidence scores.
    
    Parameters:
    ground_truth (array-like): True class indices (shape: [n_samples])
    predictions (np.ndarray): Prediction scores matrix (shape: [n_samples, n_classes])
    k (int): Number of top predictions to consider
    
    Returns:
    float: Top-k accuracy between 0.0 and 1.0
    """
    ground_truth = np.asarray(ground_truth)
    top_k = np.argsort(predictions, axis=1)[:, -k:]
    correct = np.any(top_k == ground_truth.reshape(-1, 1), axis=1)
    return np.mean(correct)

def main(args, device):
    # Load the dataset
    dataset = get_dataset(args.dataset_name, args.task_name)
    
    # Prepare the zero-shot dataset
    test_imgs, test_labels, labels = prep_zeroshot_dataset(dataset, args.split, args.sample_size)
    
    # Load the model
    model, tokenizer, preprocess = load_model(args.model_name)
    model.to(device)
    model.eval()
    
    images = torch.stack(test_imgs).to(device)
    texts = tokenizer([args.template + l for l in labels], context_length=args.context_length).to(device)

    print(f"Number of test images: {len(test_imgs)}")
    print(f"Number of labels: {len(labels)}")
    with torch.no_grad():
        image_features, text_features, logit_scale = model(images, texts)

        logits = (logit_scale * image_features @ text_features.t()).detach().softmax(dim=-1)
        sorted_indices = torch.argsort(logits, dim=-1, descending=True)

        logits = logits.cpu().numpy()
        sorted_indices = sorted_indices.cpu().numpy()

    top_k = len(labels) if args.top_k == -1 else args.top_k
    
    metadata_list = []
    for i, _ in enumerate(test_imgs):
        pred = labels[sorted_indices[i][0]]

        top_probs = []
        for j in range(top_k):
            jth_index = sorted_indices[i][j]
            top_probs.append(f"{labels[jth_index]}: {logits[i][jth_index] * 100:.1f}")
        
        metadata = {'top_probs': '\n'.join(top_probs),
                    'true_label': labels[test_labels[i]]}
        metadata_list.append(metadata)

    # Plot the images with metadata
    plot_images_with_metadata(random.sample(test_imgs, 4), metadata_list)

    # Calculate top-k accuracy
    top_k_accuracy_value = top_k_accuracy(test_labels, logits, args.top_k)
    print(f"Top-{top_k} accuracy: {top_k_accuracy_value*100:.2f}")

    return None

if __name__ == "__main__":
    # Parse command line arguments
    parser.add_argument("--dataset_name", type=str, default="dr_regular")
    parser.add_argument("--task_name", type=str, default="DR level")
    parser.add_argument("--model_name", type=str, default="biomedclip_local")
    parser.add_argument("--template", type=str, default="this is a retinal fundus image showing indications of ")
    parser.add_argument("--context_length", type=int, default=256)    
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--sample_size", type=int, default=-1)
    parser.add_argument("--top_k", type=int, default=1)
    args = parser.parse_args()

    # Set the device to GPU if available, otherwise CPU
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")
    #TODO: Download the model if not already downloaded
    
    # Call the main function
    main(args, device)
    print("Zero-shot evaluation completed.")
