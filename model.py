import torch
import torch.nn as nn
import torch.nn.functional as F

class Lightweight1DCNN(nn.Module):
    """
    Our lightweight 1D-CNN architecture.
    Input shape: (batch_size, 12, 2500)
    Output shape: (batch_size, 2)
    """
    def __init__(self, num_classes=2):
        super(Lightweight1DCNN, self).__init__()
        
        # --- Convolutional Block 1 ---
        # Reasoning: 12 input channels (leads), 32 output filters.
        # Kernel size 5 is a small window to find local patterns.
        self.conv1 = nn.Conv1d(in_channels=12, out_channels=32, kernel_size=5, stride=1, padding=2)
        # Reasoning: MaxPool halves the signal length (2500 -> 1250)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.1) # Regularization

        # --- Convolutional Block 2 ---
        # Reasoning: 32 input channels (from conv1), 64 output filters.
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        # Reasoning: MaxPool halves the signal length (1250 -> 625)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.1)

        # --- Convolutional Block 3 ---
        # Reasoning: 64 input channels (from conv2), 128 output filters.
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        # Reasoning: MaxPool halves the signal length (625 -> 312)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.1)

        # --- Classifier Head ---
        # Reasoning: We flatten the output of the last conv block.
        # The flattened size is 128 (channels) * 312 (length) = 39936
        self.flatten = nn.Flatten()
        
        # Reasoning: A dense layer for classification.
        self.fc1 = nn.Linear(in_features=128 * 312, out_features=128)
        self.dropout4 = nn.Dropout(0.5) # Higher dropout for dense layers
        
        # Reasoning: The final output layer. 2 units for our 2 classes.
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x):
        """
        Defines the forward pass of the data through the network.
        """
        # Block 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Block 3
        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Classifier Head
        x = self.flatten(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout4(x)
        
        # Final output (logits)
        x = self.fc2(x)
        
        return x

# --- Test the Model (if this file is run directly) ---
if __name__ == "__main__":
    print("Testing the model architecture...")
    
    # Create a dummy input batch
    # (batch_size, channels, length)
    dummy_data = torch.randn(32, 12, 2500)
    
    # Initialize the model
    model = Lightweight1DCNN(num_classes=2)
    
    # Pass the data through the model
    output = model(dummy_data)
    
    # --- 1. Check Output Shape ---
    print(f"\nDummy input shape: {dummy_data.shape}")
    print(f"Model output shape: {output.shape}")
    
    # Assert checks
    assert output.shape == (32, 2), "Output shape is incorrect!"
    print("\nCheck 1: Output shape is correct (32, 2).")
    
    # --- 2. Check Parameter Count (Our "Lightweight" Goal) ---
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nCheck 2: Total trainable parameters: {total_params:,}")
    
    if total_params < 10000000: # 10 Million
        print("Model is lightweight. Test passed!")
    else:
        print("Model is NOT lightweight. Test failed.")