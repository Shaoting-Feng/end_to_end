import pandas as pd

INPUT_CSV = "AzureLLMInferenceTrace_conv.csv"
OUTPUT_CSV = "timestamp.csv"

# Load CSV
df = pd.read_csv(INPUT_CSV)

# Convert TIMESTAMP to datetime
df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])

# Compute relative timestamps
t0 = df["TIMESTAMP"].iloc[0]
df["relative_seconds"] = (df["TIMESTAMP"] - t0).dt.total_seconds()

# Reorder columns: relative_seconds, ContextTokens, GeneratedTokens
out = df[["relative_seconds", "ContextTokens", "GeneratedTokens"]]

# Save
out.to_csv(OUTPUT_CSV, index=False)

print("Done. Saved to", OUTPUT_CSV)
