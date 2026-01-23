import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def main(csv_path1, csv_path2):
    # 1. 读取 CSV
    df1 = pd.read_csv(csv_path1)
    df2 = pd.read_csv(csv_path2)

    # 2. 数据处理：对齐时间 (Normalize Time)
    # 我们假设数据是按时间排序的，或者用 .min() 找到最早的时间
    # 将绝对时间戳转换为从 0 开始的"相对时间" (Elapsed Time)
    
    # 注意：如果你的 timestamp 是字符串格式（如 "2023-01-01..."），
    # 需要先用 pd.to_datetime() 转换。这里假设它是数值(Unix时间戳或Step)。
    
    # 处理第一个文件
    start_time1 = df1["timestamp"].min()
    df1["relative_time"] = df1["timestamp"] - start_time1

    # 处理第二个文件
    start_time2 = df2["timestamp"].min()
    df2["relative_time"] = df2["timestamp"] - start_time2

    # ---- Plot: Relative Time vs Tokens ----
    
    # [修改点 1] figsize=(24, 6) -> 将宽度拉得很长
    plt.figure(figsize=(24, 6))

    # Plot data from first CSV
    plt.plot(
        df1["relative_time"],  # [修改点 2] 使用相对时间作为 X 轴
        df1["total_num_scheduled_tokens"], 
        marker="o", 
        markersize=4,          # 稍微调小一点点，因为图很长数据可能很多
        linestyle="-", 
        alpha=0.7,
        label=os.path.basename(csv_path1)
    )

    # Plot data from second CSV
    plt.plot(
        df2["relative_time"],  # [修改点 2] 使用相对时间作为 X 轴
        df2["total_num_scheduled_tokens"], 
        marker="x", 
        markersize=4,
        linestyle="--", 
        alpha=0.7, 
        label=os.path.basename(csv_path2)
    )

    plt.xlabel("Elapsed Time (Relative Timestamp)") # X轴标签改为经过的时间
    plt.ylabel("Total Num Scheduled Tokens")
    plt.title("Comparison: Scheduled Tokens (Time Aligned)")
    
    plt.grid(True, linestyle=':', alpha=0.6) # 加个网格线看起来更清楚
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("plot_batch_size.png")
    print("Saved plot_batch_size.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv1", required=True, help="Path to first CSV file")
    parser.add_argument("--csv2", required=True, help="Path to second CSV file")
    args = parser.parse_args()

    main(args.csv1, args.csv2)