import pandas as pd

metadata_file_path = 'ptbxl_database.csv' 

print("Loading metadata from:", metadata_file_path)

try:
    df = pd.read_csv(metadata_file_path, index_col='ecg_id')
    
    print("\nSuccessfully loaded metadata!")
    
    # Display the first 5 rows
    print("\n--- First 5 Rows (Head) ---")
    print(df.head())
    
    # Display a summary of all columns, their types, and non-null counts
    print("\n--- DataFrame Info ---")
    df.info()
    
    # Specifically, let's look at the 'scp_codes' column for one patient
    print("\n--- Example 'scp_codes' Entry ---")
    # Using .iloc[0] to get the first row in the table
    print(df.iloc[0]['scp_codes'])

except FileNotFoundError:
    print(f"Error: File not found at {metadata_file_path}")
    print("Please make sure 'ptbxl_database.csv' is in the same directory.")