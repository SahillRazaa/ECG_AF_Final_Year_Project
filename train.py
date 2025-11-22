import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score, roc_auc_score

# --- Import our custom modules ---
from dataset import setup_dataloaders
from model import Lightweight1DCNN

# --- Configuration ---
PROCESSED_DATA_DIR = "processed_data"
METADATA_FILE = os.path.join(PROCESSED_DATA_DIR, "final_metadata.csv")
BATCH_SIZE = 32
LEARNING_RATE = 0.0001 # A small learning rate is a good, stable start
NUM_EPOCHS = 20
MODEL_SAVE_PATH = "best_model.pth"

# --- 1. Set up Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

# --- 2. Training Function ---
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train() # Set model to training mode
    running_loss = 0.0
    
    # Use tqdm for a progress bar
    for signals, labels in tqdm(dataloader, desc="Training"):
        # Move data to the selected device
        signals, labels = signals.to(device), labels.to(device)
        
        # 1. Zero the gradients
        optimizer.zero_grad()
        
        # 2. Forward pass
        outputs = model(signals)
        
        # 3. Calculate loss
        loss = criterion(outputs, labels)
        
        # 4. Backward pass (backpropagation)
        loss.backward()
        
        # 5. Update weights
        optimizer.step()
        
        running_loss += loss.item() * signals.size(0)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

# --- 3. Validation Function ---
def validate_one_epoch(model, dataloader, criterion, device):
    model.eval() # Set model to evaluation mode
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    # We don't need to track gradients during validation
    with torch.no_grad():
        for signals, labels in tqdm(dataloader, desc="Validating"):
            signals, labels = signals.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(signals)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Get predictions (the class with the highest score)
            # outputs.shape is [32, 2]. argmax(dim=1) finds the index (0 or 1)
            preds = torch.argmax(outputs, dim=1)
            
            running_loss += loss.item() * signals.size(0)
            
            # Collect all labels and predictions for metrics
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0) # zero_division handles edge cases
    recall = recall_score(all_labels, all_preds, zero_division=0) # Sensitivity
    precision = precision_score(all_labels, all_preds, zero_division=0)
    
    # Specificity calculation
    # True Negatives / (True Negatives + False Positives)
    tn = np.sum((np.array(all_labels) == 0) & (np.array(all_preds) == 0))
    fp = np.sum((np.array(all_labels) == 0) & (np.array(all_preds) == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return epoch_loss, accuracy, f1, recall, precision, specificity

# --- 4. Main Training Loop ---
def main():
    # --- Setup Data ---
    train_loader, val_loader, _ = setup_dataloaders(METADATA_FILE, BATCH_SIZE)
    if train_loader is None:
        return # Exit if data setup failed

    # --- Setup Model ---
    model = Lightweight1DCNN(num_classes=2).to(device)
    
    # --- Setup Loss and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_f1 = 0.0 # We will save the model with the best F1 score
    
    print("\n--- Starting Training ---")
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch {epoch+1} Train Loss: {train_loss:.4f}")
        
        # Validate
        val_loss, acc, f1, recall, prec, spec = validate_one_epoch(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1} Validation Loss: {val_loss:.4f}")
        print(f"  Accuracy: {acc:.4f}  |  F1-Score: {f1:.4f}")
        print(f"  Sensitivity (Recall): {recall:.4f}  |  Specificity: {spec:.4f}")
        
        # --- Save the Best Model ---
        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"*** New best model saved with F1-Score: {f1:.4f} ***")
            
    print("\n--- Training Finished ---")
    print(f"Best validation F1-Score: {best_val_f1:.4f}")
    print(f"Best model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()