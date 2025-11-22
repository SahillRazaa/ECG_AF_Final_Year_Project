import os
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample
from tqdm import tqdm
import glob

# --- PLEASE SET THIS ---
# Point this to the CPSC 2018 training data folder
# e.g., "D:/Downloads/PhysioNetChallenge2020_Training_CPSC/"
# (You've already set this correctly to "cpsc_2018")
CPSC_DATA_DIR = "cpsc_2018"
# ---------------------

# --- Configuration ---
OUTPUT_DIR = "processed_cpsc_data"
TARGET_FS = 250
AFIB_CODE = '164889003'
NORM_CODE = '426783006' # This is 'Sinus Rhythm' (NSR)

# --- 1. Create Output Directory ---
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created directory: {OUTPUT_DIR}")

# --- 2. Signal Processing Functions (COPIED from preprocess.py) ---
# (These are unchanged and correct)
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

def preprocess_signal(signal_data, original_fs):
    try:
        if np.isnan(signal_data).any():
            print(f"Warning: NaN values found, skipping...")
            return None

        target_num_samples = int(signal_data.shape[0] * TARGET_FS / original_fs)
        signal_resampled = resample(signal_data, target_num_samples)

        b, a = get_butter_bandpass_filter(0.5, 40, TARGET_FS, order=4)
        signal_filtered = apply_filter(signal_resampled, b, a)

        mean = np.mean(signal_filtered, axis=0)
        std = np.std(signal_filtered, axis=0)
        std[std == 0] = 1e-8
        signal_normalized = (signal_filtered - mean) / std
        
        return signal_normalized
    except Exception as e:
        print(f"Error processing signal: {e}")
        return None

# --- 3. Main Processing Loop (THE CORRECTED VERSION) ---
def process_cpsc_data():
    if CPSC_DATA_DIR == "PLEASE_SET_YOUR_PATH_TO_CPSC_DATA":
        print("Error: Please set the 'CPSC_DATA_DIR' variable at the top of the script.")
        return

    print(f"Scanning for .hea files in: {CPSC_DATA_DIR}")
    
    header_files = glob.glob(os.path.join(CPSC_DATA_DIR, '**', '*.hea'), recursive=True)
    print(f"Found {len(header_files)} total header files.")
    
    final_metadata = [] 
    
    for header_path in tqdm(header_files, desc="Processing CPSC Data"):
        record_path_base = header_path.replace('.hea', '')
        record_name = os.path.basename(record_path_base)
        
        try:
            # --- THIS IS THE FIXED BLOCK ---
            # 1. Load the entire record (header + signal) ONCE
            record = wfdb.rdrecord(record_path_base)
            
            # 2. Check header info from the record object
            if record.n_sig != 12:
                continue 
            if record.fs != 500:
                continue 
                
            # 3. Find Diagnoses (SNOMED Codes) from the record object
            dx_codes = []
            for line in record.comments:
                if line.startswith('Dx:'):
                    codes_str = line.split(': ')[1]
                    dx_codes = [code.strip() for code in codes_str.split(',')]
                    break
            
            if not dx_codes:
                continue 
                
            # 4. Apply Labeling Logic
            label = None
            if AFIB_CODE in dx_codes:
                label = 1
            elif NORM_CODE in dx_codes:
                label = 0
            
            if label is None:
                continue
                
            # 5. Get Signal Data from the record object
            signal_data = record.p_signal
            # --- END OF FIXED BLOCK ---

            # 6. Preprocess the Signal
            processed_data = preprocess_signal(signal_data, record.fs)
            
            if processed_data is not None:
                # 7. Save the processed .npy file
                new_filename = os.path.join(OUTPUT_DIR, f"{record_name}.npy")
                np.save(new_filename, processed_data)
                
                final_metadata.append({
                    'cpsc_filename': new_filename,
                    'label': label
                })

        except Exception as e:
            # This will catch other errors, like corrupted files
            print(f"Error processing {record_name}: {e}")

    # --- 4. Create and Save Final CPSC DataFrame ---
    df_final_cpsc = pd.DataFrame(final_metadata)
    
    if len(df_final_cpsc) == 0:
        print("\n--- Processing Finished ---")
        print("Error: No valid AFIB or NORM signals were found.")
        print("Please double-check your 'CPSC_DATA_DIR' path.")
        return

    final_csv_path = os.path.join(OUTPUT_DIR, "cpsc_final_metadata.csv")
    df_final_cpsc.to_csv(final_csv_path, index=False)
    
    print("\n--- CPSC Processing Complete ---")
    print(f"Successfully processed {len(df_final_cpsc)} files.")
    print(f"Clean metadata saved to: {final_csv_path}")
    print("\nClass Distribution:")
    print(df_final_cpsc['label'].value_counts())

if __name__ == "__main__":
    process_cpsc_data()