import torch
import torch.nn as nn
import torch.nn.functional as F

class Lightweight1DCNN_v2(nn.Module):
    """
    Our V2 lightweight 1D-CNN architecture.
    This version uses Global Average Pooling to replace the large
    fully-connected layer, drastically reducing parameters and
    acting as a strong regularizer.
    
    Input shape: (batch_size, 12, 2500)
    Output shape: (batch_size, 2)
    """
    def __init__(self, num_classes=2):
        super(Lightweight1DCNN_v2, self).__init__()
        
        # --- Convolutional Blocks (Unchanged) ---
        self.conv1 = nn.Conv1d(in_channels=12, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.1)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.1)

        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.1)
        # Output shape after this block: (B, 128, 312)

        # --- Classifier Head (V2 - The big change) ---
        
        # Reasoning: Replaces the 5.1M parameter fc1 layer.
        # This layer takes the (B, 128, 312) tensor and averages
        # across the 312-sample dimension, resulting in (B, 128, 1).
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Flattens the (B, 128, 1) tensor to (B, 128)
        self.flatten = nn.Flatten()
        
        # A single dropout layer for the head
        self.dropout_head = nn.Dropout(0.5)
        
        # The final, lightweight classifier layer.
        # It takes 128 features, not 39,936!
        self.fc_out = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x):
        """
        Defines the forward pass of the data through the V2 network.
        """
        # --- Convolutional Blocks (Unchanged) ---
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # --- Classifier Head (V2) ---
        x = self.global_avg_pool(x) # Shape: (B, 128, 1)
        x = self.flatten(x)          # Shape: (B, 128)
        x = self.dropout_head(x)
        x = self.fc_out(x)           # Shape: (B, 2)
        
        return x

# --- Test the Model (if this file is run directly) ---
if __name__ == "__main__":
    print("Testing the V2 model architecture...")
    
    # Create a dummy input batch
    # (batch_size, channels, length)
    dummy_data = torch.randn(32, 12, 2500)
    
    # Initialize the model
    model = Lightweight1DCNN_v2(num_classes=2)
    
    # Pass the data through the model
    output = model(dummy_data)
    
    # --- 1. Check Output Shape ---
    print(f"\nDummy input shape: {dummy_data.shape}")
    print(f"Model output shape: {output.shape}")
    
    assert output.shape == (32, 2), "Output shape is incorrect!"
    print("\nCheck 1: Output shape is correct (32, 2).")
    
    # --- 2. Check Parameter Count (Our "Lightweight" Goal) ---
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nCheck 2: Total trainable parameters: {total_params:,}")
    
    if total_params < 500000: # Our V1 model was 5.1M
        print("Model is TRULY lightweight. Test passed!")
    else:
        print("Model is still too large. Test failed.")