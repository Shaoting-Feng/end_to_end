import pandas as pd
import sys

def calculate_averages_from_csv(file_path):
    """
    Reads a CSV file, calculates the average of 'ttft' and 'itl' columns,
    and prints the results.

    Args:
        file_path (str): The path to the input CSV file.
    """
    try:
        # 1. Read the CSV file into a pandas DataFrame
        # Assumes the first row contains the column names 'ttft' and 'itl'
        df = pd.read_csv(file_path)

        # 2. Ensure the required columns exist
        required_columns = ['ttft', 'itl']
        if not all(col in df.columns for col in required_columns):
            print(f"Error: CSV must contain columns named 'ttft' and 'itl'.", file=sys.stderr)
            print(f"Found columns: {list(df.columns)}", file=sys.stderr)
            return

        # 3. Calculate the mean (average) for each specified column
        # .mean() automatically handles non-numeric values by ignoring them (if they can't be coerced)
        # and calculates the average of the valid numeric entries.
        avg_ttft = df['ttft'].mean()
        avg_itl = df['itl'].mean()

        # 4. Output the results
        print("-" * 30)
        print(f"CSV File Processed: {file_path}")
        print("-" * 30)
        print(f"Average TTFT (Time To First Token): {avg_ttft:.4f}")
        print(f"Average ITL (Inter-Token Latency): {avg_itl:.4f}")
        print("-" * 30)

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.", file=sys.stderr)
    except pd.errors.EmptyDataError:
        print(f"Error: The file '{file_path}' is empty.", file=sys.stderr)
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)


if __name__ == "__main__":
    # Check if a file path was provided as a command-line argument
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <path_to_your_csv_file>", file=sys.stderr)
        # Optionally, you can call it with a dummy file for testing if you set one up
        # calculate_averages_from_csv("data.csv")
    else:
        # Get the file path from the command line
        csv_file_path = sys.argv[1]
        calculate_averages_from_csv(csv_file_path)