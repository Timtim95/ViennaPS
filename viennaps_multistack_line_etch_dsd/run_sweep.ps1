python designs/generate_dsd.py
python src/run_sweep.py --design designs/dsd_17_runs.csv --output-root runs --results results
python src/plot_results.py --summary results/summary_metrics.csv
