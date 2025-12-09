import pandas as pd
import matplotlib.pyplot as plt
import argparse

def main(csv_path):
    df = pd.read_csv(csv_path)

    # ---- Plot 1: timestamp vs tokens ----
    plt.figure(figsize=(10, 4))
    plt.plot(df["timestamp"], df["total_num_scheduled_tokens"], marker="o")
    plt.xlabel("timestamp")
    plt.ylabel("total_num_scheduled_tokens")
    plt.title("Scheduled Tokens Over Time (Timestamp X-axis)")
    plt.tight_layout()
    plt.savefig("plot_timestamp.png")
    print("Saved plot_timestamp.png")

    # ---- Plot 2: index vs tokens (useful when all timestamps are identical) ----
    plt.figure(figsize=(10, 4))
    plt.plot(df.index, df["total_num_scheduled_tokens"], marker="o")
    plt.xlabel("row index")
    plt.ylabel("total_num_scheduled_tokens")
    plt.title("Scheduled Tokens Over Time (Index X-axis)")
    plt.tight_layout()
    plt.savefig("plot_index.png")
    print("Saved plot_index.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    args = parser.parse_args()

    main(args.csv)
