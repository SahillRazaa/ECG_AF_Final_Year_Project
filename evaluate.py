import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, accuracy_score, recall_score, precision_score, 
    confusion_matrix, roc_auc_score
)
from tqdm import tqdm
import os
import seaborn as sn
import matplotlib.pyplot as plt

# --- Import our custom modules ---
from dataset import setup_dataloaders
from model import Lightweight1DCNN

# --- Configuration ---
PROCESSED_DATA_DIR = "processed_data"
METADATA_FILE = os.path.join(PROCESSED_DATA_DIR, "final_metadata.csv")
BATCH_SIZE = 32
MODEL_PATH = "best_model.pth" # The model we saved from training

# --- 1. Set up Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

# --- 2. Evaluation Function ---
# (This is a slightly upgraded version of our validation function)
def evaluate_model(model, dataloader, criterion, device):
    model.eval() # Set model to evaluation mode
    running_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = [] # To calculate ROC-AUC
    
    with torch.no_grad():
        for signals, labels in tqdm(dataloader, desc="Evaluating"):
            signals, labels = signals.to(device), labels.to(device)
            
            outputs = model(signals)
            loss = criterion(outputs, labels)
            
            # Get predictions (class index)
            preds = torch.argmax(outputs, dim=1)
            
            # Get probabilities for the "positive" class (AFIB)
            # We use softmax to convert logits to probabilities
            probs = torch.softmax(outputs, dim=1)[:, 1] 
            
            running_loss += loss.item() * signals.size(0)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    
    # --- Calculate All Metrics ---
    metrics = {}
    metrics['loss'] = epoch_loss
    metrics['accuracy'] = accuracy_score(all_labels, all_preds)
    metrics['f1'] = f1_score(all_labels, all_preds, zero_division=0)
    metrics['recall'] = recall_score(all_labels, all_preds, zero_division=0)
    metrics['precision'] = precision_score(all_labels, all_preds, zero_division=0)
    metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)
    
    # Calculate Specificity
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return metrics, cm

# --- 3. Plot Confusion Matrix Function ---
def plot_confusion_matrix(cm, class_names,   title):
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    plt.figure(figsize=(6, 4))
    sn.heatmap(df_cm, annot=True, fmt='g', cmap='Blues')
    plt.title(title)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig("results/internal_validation_confusion_matrix.png")
    print("Confusion matrix plot saved to results/internal_validation_confusion_matrix.png")
    plt.show()

# --- 4. Main Evaluation Script ---
def main():
    # --- Setup Data ---
    # We only need the test_loader this time
    _, _, test_loader = setup_dataloaders(METADATA_FILE, BATCH_SIZE)
    if test_loader is None:
        print("Failed to load data.")
        return

    # --- Setup Model ---
    model = Lightweight1DCNN(num_classes=2).to(device)
    
    # --- Load the Best Model Weights ---
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"Successfully loaded best model from: {MODEL_PATH}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Please run train.py first to generate the model.")
        return
        
    # --- Setup Loss Function ---
    criterion = nn.CrossEntropyLoss()
    
    # --- Run Evaluation ---
    metrics, cm = evaluate_model(model, test_loader, criterion, device)
    
    # --- Print the Final Report ---
    print("\n--- Final Test Results (Internal Validation) ---")
    print(f"  Test Loss:     {metrics['loss']:.4f}")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  F1-Score:      {metrics['f1']:.4f}  <-- Primary Metric")
    print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
    print(f"  Sensitivity (Recall): {metrics['recall']:.4f} (AFIB detection rate)")
    print(f"  Specificity:   {metrics['specificity']:.4f} ('Normal' detection rate)")
    print(f"  Precision:     {metrics['precision']:.4f}")

    # Save metrics to a CSV file
    df_metrics = pd.DataFrame([metrics]) # [metrics] makes it a 1-row DataFrame
    df_metrics.to_csv("results/internal_validation_metrics.csv", index=False)
    print("Final metrics saved to results/internal_validation_metrics.csv")
    
    print("\n--- Confusion Matrix ---")
    class_names = ['0: NORM', '1: AFIB']
    print(cm)
    print("\n(Rows are Actual, Columns are Predicted)")
    
    # Plot the matrix
    plot_confusion_matrix(cm, class_names, "Confusion Matrix - PTB-XL Test Set (Fold 10)")

if __name__ == "__main__":
    main()