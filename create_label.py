import pandas as pd
import ast

print("Loading metadata...")
try:
    df = pd.read_csv('ptbxl_database.csv', index_col='ecg_id')
    df_scp = pd.read_csv('scp_statements.csv', index_col=0)
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please make sure 'ptbxl_database.csv' and 'scp_statements.csv' are in the same directory.")
    exit()

print("Metadata loaded successfully.")

print("Parsing 'scp_codes' column...")
df['scp_codes_dict'] = df['scp_codes'].apply(ast.literal_eval)
print("'scp_codes' column parsed.")

def assign_label(scp_dict):
    if 'AFIB' in scp_dict:
        return 1
    if 'NORM' in scp_dict:
        return 0
    return None

print("Applying labeling logic...")
df['label'] = df['scp_codes_dict'].apply(assign_label)

df_project = df[df['label'].notna()].copy()

df_project['filename'] = df_project['filename_hr'] 

df_project['label'] = df_project['label'].astype(int)

print("\n--- Project Dataset Report ---")
print(f"Total ECGs found for our project: {len(df_project)}")
print("\nClass Distribution:")
print(df_project['label'].value_counts())

print("\nExample of our final DataFrame:")
print(df_project[['filename', 'age', 'sex', 'scp_codes_dict', 'label']].head())

print(f"\nWe will be working with {len(df_project)} signals.")
print("Label 1 = Atrial Fibrillation ('AFIB')")
print("Label 0 = Normal Sinus Rhythm ('NORM')")