"""
main.py
-------
Customer Segmentation System — Full Pipeline Runner
----------------------------------------------------
Author  : R Pranav
Project : K-Means Clustering | Intrainz AI Internship

Run this file to execute the complete pipeline:
  1. Load and clean transaction data
  2. Build RFM features
  3. Preprocess (outlier cap, log transform, standardize)
  4. Determine optimal k (Elbow + Silhouette + Davies-Bouldin)
  5. Train final K-Means model
  6. Profile and label customer segments
  7. Generate all visualizations
  8. Export segmented data to CSV

Usage:
  python main.py
  python main.py --data data/Online\ Retail.xlsx
  python main.py --data data/transactions.csv --k 4
"""

import argparse
import sys
import os

# Make src/ importable regardless of where the script is run from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess    import load_data, clean_data, build_rfm, preprocess_rfm
from find_optimal_k import compute_metrics, suggest_optimal_k, plot_metrics
from train_model   import train_kmeans, profile_clusters, save_results
from visualize     import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(
        description="Customer Segmentation System using K-Means Clustering"
    )
    parser.add_argument(
        "--data",
        type    = str,
        default = "data/Online Retail.xlsx",
        help    = "Path to the raw transaction dataset (.xlsx or .csv)",
    )
    parser.add_argument(
        "--k",
        type    = int,
        default = None,
        help    = "Force a specific k (default: auto-detected)",
    )
    parser.add_argument(
        "--k_max",
        type    = int,
        default = 10,
        help    = "Maximum k to evaluate when auto-detecting (default: 10)",
    )
    parser.add_argument(
        "--output_dir",
        type    = str,
        default = "outputs",
        help    = "Directory to save plots and CSV (default: outputs/)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Customer Segmentation System")
    print("  K-Means Clustering | Intrainz AI Internship")
    print("  Author: R Pranav")
    print("=" * 60)

    # ── Step 1 & 2: Load, clean, build RFM
    df_raw   = load_data(args.data)
    df_clean = clean_data(df_raw)
    rfm      = build_rfm(df_clean)

    # ── Step 3: Preprocess
    rfm_clean, X, scaler = preprocess_rfm(rfm)

    # ── Step 4: Determine optimal k
    if args.k is None:
        print(f"\n[Optimal k] Auto-detecting (evaluating k=2 to k={args.k_max}) ...")
        metrics   = compute_metrics(X, k_range=range(2, args.k_max + 1))
        optimal_k = suggest_optimal_k(metrics)
        plot_metrics(metrics, optimal_k, output_dir=args.output_dir)
    else:
        optimal_k = args.k
        print(f"\n[Optimal k] Using user-specified k = {optimal_k}")

    # ── Step 5: Train final model
    model = train_kmeans(X, k=optimal_k)

    # ── Step 6: Profile clusters
    profile, rfm_segmented = profile_clusters(rfm_clean, model.labels_)

    print("\n  Final Segment Summary:")
    print(profile[["Cluster", "Segment", "Customer_Count",
                   "Mean_Recency", "Mean_Frequency", "Mean_Monetary"]].to_string(index=False))

    # ── Step 7: Visualize
    generate_all_plots(rfm_segmented, output_dir=args.output_dir)

    # ── Step 8: Save results
    save_results(rfm_segmented, output_dir=args.output_dir)

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print(f"  Outputs saved to: {os.path.abspath(args.output_dir)}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
