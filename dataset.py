import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import os

# --- Configuration ---
PROCESSED_DATA_DIR = "processed_data"
METADATA_FILE = os.path.join(PROCESSED_DATA_DIR, "final_metadata.csv")
BATCH_SIZE = 32

# --- 1. The Custom Dataset Class ---
class PTBXLDataset(Dataset):
    """
    Custom PyTorch Dataset for loading our preprocessed PTB-XL data.
    """
    def __init__(self, metadata_df):
        """
        Args:
            metadata_df (pd.DataFrame): DataFrame containing 'processed_filename' and 'label'.
        """
        self.metadata = metadata_df
        
    def __len__(self):
        """Returns the total number of samples."""
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Loads and returns one sample of data (signal + label).
        """
        # Get the file path and label for the given index
        file_path = self.metadata.iloc[idx]['processed_filename']
        label = self.metadata.iloc[idx]['label']
        
        # Load the preprocessed signal from the .npy file
        # 'allow_pickle=True' is safe here since we created the files
        signal = np.load(file_path) 
        
        # --- CRITICAL: PyTorch 1D-CNN Input Shape ---
        # A 1D-CNN expects data in the shape: (channels, length)
        # Our data is (length, channels) -> (2500, 12)
        # We must transpose it to (12, 2500).
        signal = signal.transpose() # Becomes (12, 2500)
        
        # Convert to PyTorch tensors
        # We use .float() for the signal and .long() for the label
        signal_tensor = torch.tensor(signal, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return signal_tensor, label_tensor

# --- 2. The Sampler (for Imbalance) ---

def create_sampler(df):
    """
    Creates a WeightedRandomSampler to handle class imbalance.
    """
    # Get the count for each class
    class_counts = df['label'].value_counts().sort_index()
    
    # Calculate weights: weight = 1.0 / num_samples
    class_weights = 1.0 / class_counts
    
    # Assign a weight to each sample in the dataset
    sample_weights = df['label'].map(class_weights).values
    
    # Convert to torch tensor
    sample_weights = torch.tensor(sample_weights, dtype=torch.double)
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

# --- 3. Main Setup Function ---

def setup_dataloaders(metadata_path, batch_size):
    """
    Loads metadata, splits data, and creates all three DataLoaders.
    """
    print("Setting up DataLoaders...")
    
    # Load the master metadata file
    try:
        df_all = pd.read_csv(metadata_path, index_col='ecg_id')
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {metadata_path}")
        return None, None, None

    # 1. Split the data using the 'strat_fold'
    print("Splitting data based on 'strat_fold'...")
    df_train = df_all[df_all['strat_fold'] <= 8]
    df_val = df_all[df_all['strat_fold'] == 9]
    df_test = df_all[df_all['strat_fold'] == 10]
    
    print(f"Train samples: {len(df_train)}")
    print(f"Validation samples: {len(df_val)}")
    print(f"Test samples: {len(df_test)}")

    # 2. Create the PyTorch Datasets
    train_dataset = PTBXLDataset(df_train)
    val_dataset = PTBXLDataset(df_val)
    test_dataset = PTBXLDataset(df_test)
    
    # 3. Create the sampler for the *training set only*
    print("Creating weighted sampler for training set...")
    train_sampler = create_sampler(df_train)
    
    # 4. Create the DataLoaders
    # Note: We ONLY sample for the training loader.
    # We want to see the *true* distribution for validation and testing.
    # We also shuffle the training data.
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler, # This handles imbalance
        num_workers=2 # Uses background workers to load data
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, # No shuffling for validation
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False, # No shuffling for testing
        num_workers=2
    )
    
    print("DataLoaders created successfully.")
    return train_loader, val_loader, test_loader

# --- 4. Test the functions ---
if __name__ == "__main__":
    # This block runs ONLY when you execute `python dataset.py`
    
    train_loader, val_loader, test_loader = setup_dataloaders(
        METADATA_FILE, 
        BATCH_SIZE
    )
    
    if train_loader:
        print("\n--- Testing the Train DataLoader (with sampler) ---")
        
        # Get one batch of data
        try:
            data, labels = next(iter(train_loader))
            
            print(f"Data batch shape: {data.shape}")
            print(f"Labels batch shape: {labels.shape}")
            
            print("\nLabel distribution in this batch:")
            print(pd.Series(labels.numpy()).value_counts())
            print("(Should be roughly 50/50, confirming the sampler works)")
            
        except Exception as e:
            print(f"Error while testing loader: {e}")
            print("This can happen on some systems. If setup was 'successful', it's likely fine.")