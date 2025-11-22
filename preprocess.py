import pandas as pd
import ast
import wfdb
import numpy as np
import os # To create new directories
from scipy.signal import butter, filtfilt, resample
from tqdm import tqdm # A library to show progress bars

# --- Global Settings ---
TARGET_FS = 250
OUTPUT_DIR = "processed_data" # New folder to save our clean data

# --- 1. Create Output Directory ---
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created directory: {OUTPUT_DIR}")

# --- 2. Signal Processing Functions (from before) ---

def get_butter_bandpass_filter(lowcut, highcut, fs, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_filter(data, b, a):
    y = np.zeros_like(data)
    for i in range(data.shape[1]):
        y[:, i] = filtfilt(b, a, data[:, i])
    return y

def preprocess_signal(filename_hr):
    try:
        record = wfdb.rdrecord(filename_hr)
        signal_data = record.p_signal
        original_fs = record.fs

        if original_fs != 500:
            print(f"Warning: Unexpected fs={original_fs} for {filename_hr}, skipping...")
            return None

        # Handle potential NaN values from wfdb read
        if np.isnan(signal_data).any():
            print(f"Warning: NaN values found in {filename_hr}, skipping...")
            return None

        target_num_samples = int(signal_data.shape[0] * TARGET_FS / original_fs)
        signal_resampled = resample(signal_data, target_num_samples)

        b, a = get_butter_bandpass_filter(0.5, 40, TARGET_FS, order=4)
        signal_filtered = apply_filter(signal_resampled, b, a)

        mean = np.mean(signal_filtered, axis=0)
        std = np.std(signal_filtered, axis=0)
        std[std == 0] = 1e-8 # Avoid division by zero
        
        signal_normalized = (signal_filtered - mean) / std
        
        return signal_normalized

    except Exception as e:
        print(f"Error processing {filename_hr}: {e}")
        return None

# --- 3. Load Metadata (from before) ---
print("Loading project metadata...")
try:
    df = pd.read_csv('ptbxl_database.csv', index_col='ecg_id')
    df['scp_codes_dict'] = df['scp_codes'].apply(ast.literal_eval)

    def assign_label(scp_dict):
        if 'AFIB' in scp_dict: return 1
        if 'NORM' in scp_dict: return 0
        return None

    df['label'] = df['scp_codes_dict'].apply(assign_label)
    df_project = df[df['label'].notna()].copy()
    df_project['filename_hr'] = df_project['filename_hr'] 
    df_project['label'] = df_project['label'].astype(int)
    
    # We also need the 'strat_fold' for splitting our data later
    df_project['strat_fold'] = df['strat_fold']

    print(f"Loaded {len(df_project)} signal records to process.")
except Exception as e:
    print(f"Error loading metadata: {e}")
    exit()

# --- 4. Main Processing Loop ---
print(f"Starting to process {len(df_project)} files. This will take a while...")

processed_filenames = []
valid_indices = []

# tqdm wraps the loop to show a progress bar
for ecg_id, row in tqdm(df_project.iterrows(), total=len(df_project)):
    
    filename_hr = row['filename_hr']
    
    # Process the signal
    processed_data = preprocess_signal(filename_hr)
    
    if processed_data is not None:
        # Create a new filename for the processed .npy file
        # It will look like: "processed_data/00017.npy"
        new_filename = os.path.join(OUTPUT_DIR, f"{ecg_id:05d}.npy")
        
        # Save the processed numpy array to the file
        np.save(new_filename, processed_data)
        
        # Store the new filename and the original index
        processed_filenames.append(new_filename)
        valid_indices.append(ecg_id)

print("\nProcessing complete.")

# --- 5. Create and Save Final Cleaned DataFrame ---
# We create a new DataFrame containing only the signals that
# were successfully processed.
df_final = df_project.loc[valid_indices].copy()

# Add the new column pointing to our .npy files
df_final['processed_filename'] = processed_filenames

# We only need these columns for our model
columns_to_keep = ['processed_filename', 'label', 'strat_fold', 'age', 'sex']
df_final = df_final[columns_to_keep]

# Save this final "master list" to a new CSV
final_csv_path = os.path.join(OUTPUT_DIR, "final_metadata.csv")
df_final.to_csv(final_csv_path, index_label='ecg_id')

print(f"\nSuccessfully processed {len(df_final)} files.")
print(f"Your final, clean metadata file is saved at: {final_csv_path}")
print("\n--- Final Dataset Report ---")
print(df_final['label'].value_counts())
print("\n--- Example of final_metadata.csv ---")
print(df_final.head())