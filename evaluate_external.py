import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import (
    f1_score, accuracy_score, recall_score, precision_score, 
    confusion_matrix, roc_auc_score
)
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
import seaborn as sn
import matplotlib.pyplot as plt

# --- Import our custom modules ---
from model import Lightweight1DCNN

# --- Configuration ---
PROCESSED_CPSC_DIR = "processed_cpsc_data"
METADATA_FILE = os.path.join(PROCESSED_CPSC_DIR, "cpsc_final_metadata.csv")
BATCH_SIZE = 32
MODEL_PATH = "best_model.pth"
TARGET_LENGTH = 2500 # 10 seconds @ 250Hz

# --- 1. Set up Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

# --- 2. Custom Dataset for CPSC (THE FIXED VERSION) ---
class CPSCDataset(Dataset):
    def __init__(self, metadata_df):
        self.metadata = metadata_df
        
    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        file_path = self.metadata.iloc[idx]['cpsc_filename']
        label = self.metadata.iloc[idx]['label']
        
        # Load the signal (shape: (length, 12))
        signal = np.load(file_path)
        
        # --- THIS IS THE NEW, FIXED LOGIC ---
        current_length = signal.shape[0]
        
        if current_length > TARGET_LENGTH:
            # Truncate the signal
            signal = signal[:TARGET_LENGTH, :]
        elif current_length < TARGET_LENGTH:
            # Pad the signal with zeros
            padding_needed = TARGET_LENGTH - current_length
            # We pad axis 0 (length) but not axis 1 (channels)
            signal = np.pad(signal, ((0, padding_needed), (0, 0)), 'constant')
        # --- END OF NEW LOGIC ---

        # Now, signal.shape is guaranteed to be (2500, 12)
        
        # Transpose to (Channels, Length) -> (12, 2500)
        signal = signal.transpose()
        
        signal_tensor = torch.tensor(signal, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return signal_tensor, label_tensor

# --- 3. Evaluation Function (Unchanged) ---
def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for signals, labels in tqdm(dataloader, desc="Evaluating (External)"):
            signals, labels = signals.to(device), labels.to(device)
            
            outputs = model(signals)
            loss = criterion(outputs, labels)
            preds = torch.argmax(outputs, dim=1)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            
            running_loss += loss.item() * signals.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    
    metrics = {}
    metrics['loss'] = epoch_loss
    metrics['accuracy'] = accuracy_score(all_labels, all_preds)
    metrics['f1'] = f1_score(all_labels, all_preds, zero_division=0)
    metrics['recall'] = recall_score(all_labels, all_preds, zero_division=0)
    metrics['precision'] = precision_score(all_labels, all_preds, zero_division=0)
    metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)
    
    cm = confusion_matrix(all_labels, all_preds)
    
    if cm.shape == (1, 1):
        if all_labels[0] == 0:
            tn, fp, fn, tp = cm[0][0], 0, 0, 0
        else:
            tn, fp, fn, tp = 0, 0, 0, cm[0][0]
    else:
        # Check for 2x2, otherwise handle potential edge case
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else: # Handle case where it only predicted one class for all samples
            tn, fp, fn, tp = 0, 0, 0, 0 # Will result in 0 specificity
            if 0 in all_labels and 0 in all_preds:
                tn = cm[0,0]
            if 1 in all_labels and 1 in all_preds:
                tp = cm[1,1]
            if 0 in all_labels and 1 in all_preds:
                fp = cm[0,1]
            if 1 in all_labels and 0 in all_preds:
                fn = cm[1,0]

    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return metrics, cm

# --- 4. Plot Confusion Matrix Function (Unchanged) ---
def plot_confusion_matrix(cm, class_names, title, save_path):
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    plt.figure(figsize=(6, 4))
    sn.heatmap(df_cm, annot=True, fmt='g', cmap='Blues')
    plt.title(title)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Confusion matrix plot saved to {save_path}")
    plt.show()

# --- 5. Main Evaluation Script (Unchanged) ---
def main():
    print("Setting up CPSC DataLoader...")
    try:
        df_cpsc = pd.read_csv(METADATA_FILE)
    except FileNotFoundError:
        print(f"Error: CPSC Metadata file not found at {METADATA_FILE}")
        print("Please run preprocess_cpsc.py first.")
        return
    
    cpsc_dataset = CPSCDataset(df_cpsc)
    
    cpsc_loader = DataLoader(
        cpsc_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )
    print(f"Loaded {len(cpsc_dataset)} external test samples.")

    model = Lightweight1DCNN(num_classes=2).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"Successfully loaded best model from: {MODEL_PATH}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        return
        
    criterion = nn.CrossEntropyLoss()
    
    metrics, cm = evaluate_model(model, cpsc_loader, criterion, device)
    
    print("\n--- Final Test Results (EXTERNAL Validation - CPSC 2018) ---")
    print(f"  Test Loss:     {metrics['loss']:.4f}")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  F1-Score:      {metrics['f1']:.4f}  <-- Primary Metric")
    print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
    print(f"  Sensitivity (Recall): {metrics['recall']:.4f} (AFIB detection rate)")
    print(f"  Specificity:   {metrics['specificity']:.4f} ('Normal' detection rate)")
    print(f"  Precision:     {metrics['precision']:.4f}")
    
    print("\n--- Confusion Matrix ---")
    class_names = ['0: NORM', '1: AFIB']
    print(cm)
    print("\n(Rows are Actual, Columns are Predicted)")
    
    df_metrics = pd.DataFrame([metrics])
    df_metrics.to_csv("results/external_validation_metrics.csv", index=False)
    print("Final external metrics saved to results/external_validation_metrics.csv")

    plot_confusion_matrix(
        cm, 
        class_names, 
        "Confusion Matrix - CPSC 2018 (External Test)",
        "results/external_validation_confusion_matrix.png"
    )

if __name__ == "__main__":
    main()