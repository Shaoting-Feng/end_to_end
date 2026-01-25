How to run

```bash
python3 initial_requests.py --port 8000 --model meta-llama/Llama-3.1-8B-Instruct
// 删除csv
python3 run.py --in ../openai_generated_questions/intermediate_results_period/Llama-3p1-8B-Instruct/workload/1/1p7.csv --out test.csv --time_csv ../real_trace/timestamp.csv --n_rows 5000
```

A potential env variable: `BATCH_SIZE_CSV_NAME`
