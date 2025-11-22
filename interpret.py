import torch
import torch.nn as nn 
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader

from model import Lightweight1DCNN
from dataset import PTBXLDataset 

PROCESSED_DATA_DIR = "processed_data"
METADATA_FILE = os.path.join(PROCESSED_DATA_DIR, "final_metadata.csv")
MODEL_PATH = "best_model.pth"
RESULTS_DIR = "results"
TARGET_LENGTH = 2500
TARGET_FS = 250

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_in, grad_out):
    global gradients
    gradients = grad_out[0]

def get_manual_gradcam(model, target_layer, input_tensor, target_class):
    global activations, gradients
    activations = None
    gradients = None
    
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_backward_hook(backward_hook)
    
    output = model(input_tensor)
    
    model.zero_grad()
    score = output[0, target_class]
    score.backward()
    
    forward_handle.remove()
    backward_handle.remove()
    
    if gradients is None or activations is None:
        raise RuntimeError("Failed to get gradients or activations.")
        
    weights = torch.mean(gradients, dim=2)
    
    heatmap = activations * weights.unsqueeze(2)
    
    heatmap = torch.sum(heatmap, dim=1)
    heatmap = F.relu(heatmap)
    
    heatmap = heatmap.squeeze(0)
    
    heatmap = heatmap.cpu().detach().numpy()
    heatmap_tensor = torch.tensor(heatmap).unsqueeze(0).unsqueeze(0)
    upsampled_heatmap = F.interpolate(
        heatmap_tensor, size=TARGET_LENGTH, mode='linear', align_corners=False
    ).squeeze().numpy()
    
    upsampled_heatmap = (upsampled_heatmap - np.min(upsampled_heatmap)) / (np.max(upsampled_heatmap) - np.min(upsampled_heatmap))
    
    return upsampled_heatmap

def plot_gradcam_on_ecg(
    signal_1d, heatmap_1d, ecg_id, label_name, save_path
):
    fig, ax1 = plt.subplots(figsize=(15, 4))
    time = np.arange(signal_1d.shape[0]) / TARGET_FS
    
    ax1.plot(time, signal_1d, label="Processed ECG (Lead II)", color='blue')
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Amplitude (Normalized)", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True)
    
    ax2 = ax1.twinx()
    
    ax2.fill_between(
        time, heatmap_1d, color='red', alpha=0.4,
        label="Grad-CAM Heatmap (Importance)"
    )
    ax2.set_ylabel("Importance", color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(0, 1)
    
    plt.title(f"Grad-CAM for ECG ID: {ecg_id} (Predicted: {label_name})")
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Interpretability plot saved to {save_path}")
    plt.show()

def main():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    print("Loading metadata...")
    df_all = pd.read_csv(METADATA_FILE, index_col='ecg_id')
    df_test = df_all[df_all['strat_fold'] == 10]
    
    print(f"Loading model from {MODEL_PATH}...")
    model = Lightweight1DCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval() 
    
    test_dataset = PTBXLDataset(df_test)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    all_labels = []
    all_preds = []
    all_ecg_ids = df_test.index.values
    
    with torch.no_grad():
        for signals, labels in test_loader:
            signals = signals.to(device)
            outputs = model(signals)
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            
    df_results = pd.DataFrame({
        'ecg_id': all_ecg_ids, 'label': all_labels, 'pred': all_preds
    })
    
    true_positive = df_results[(df_results['label'] == 1) & (df_results['pred'] == 1)]
    true_negative = df_results[(df_results['label'] == 0) & (df_results['pred'] == 0)]
    
    tp_id = true_positive.iloc[0]['ecg_id']
    tn_id = true_negative.iloc[0]['ecg_id']
    
    print(f"Found True Positive (AFIB) sample: {tp_id}")
    print(f"Found True Negative (NORM) sample: {tn_id}")

    target_layer = model.conv3
    
    print(f"Running Grad-CAM for AFIB sample: {tp_id}...")
    
    signal_tensor, label = test_dataset[df_test.index.get_loc(tp_id)]
    input_tensor = signal_tensor.unsqueeze(0).to(device)
    
    heatmap_1d = get_manual_gradcam(model, target_layer, input_tensor, target_class=1)
    
    signal_lead_ii = signal_tensor[1, :].numpy()
    
    plot_gradcam_on_ecg(
        signal_lead_ii, heatmap_1d, tp_id, "AFIB",
        os.path.join(RESULTS_DIR, "gradcam_true_positive_afib.png")
    )

    print(f"Running Grad-CAM for NORM sample: {tn_id}...")
    
    signal_tensor, label = test_dataset[df_test.index.get_loc(tn_id)]
    input_tensor = signal_tensor.unsqueeze(0).to(device)
    
    heatmap_1d = get_manual_gradcam(model, target_layer, input_tensor, target_class=0)
    
    signal_lead_ii = signal_tensor[1, :].numpy()
    
    plot_gradcam_on_ecg(
        signal_lead_ii, heatmap_1d, tn_id, "NORM",
        os.path.join(RESULTS_DIR, "gradcam_true_negative_norm.png")
    )

if __name__ == "__main__":
    main()