"""
PHASE 5: GENERATE EVALUATION REPORT
-----------------------------------
Generate a comprehensive evaluation report from results.
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score

def load_metrics(metrics_path):
    """Load metrics from JSON file."""
    with open(metrics_path, "r") as f:
        return json.load(f)

def plot_roc_curve(fpr, tpr, auroc, output_path):
    """Plot ROC curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auroc:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label="Random Classifier")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def generate_report(metrics_path, output_dir):
    """Generate comprehensive evaluation report."""
    metrics_path = Path(metrics_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metrics
    metrics = load_metrics(metrics_path)
    
    # Create report
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("EVALUATION REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # Summary statistics
    report_lines.append("SUMMARY STATISTICS")
    report_lines.append("-" * 60)
    report_lines.append(f"Number of Normal Samples: {metrics['num_normal']}")
    report_lines.append(f"Number of Anomaly Samples: {metrics['num_anomaly']}")
    report_lines.append(f"Total Samples: {metrics['num_normal'] + metrics['num_anomaly']}")
    report_lines.append("")
    
    # Performance metrics
    report_lines.append("PERFORMANCE METRICS")
    report_lines.append("-" * 60)
    if metrics['auroc'] is not None:
        report_lines.append(f"Image-level AUROC: {metrics['auroc']:.4f}")
        
        # Plot ROC curve
        if 'fpr' in metrics and 'tpr' in metrics:
            roc_path = output_dir / "roc_curve.png"
            plot_roc_curve(
                np.array(metrics['fpr']),
                np.array(metrics['tpr']),
                metrics['auroc'],
                roc_path
            )
            report_lines.append(f"ROC curve saved to: {roc_path}")
    else:
        report_lines.append("AUROC: N/A (insufficient classes)")
    report_lines.append("")
    
    # Additional analysis
    report_lines.append("ADDITIONAL ANALYSIS")
    report_lines.append("-" * 60)
    if metrics['auroc'] is not None:
        if metrics['auroc'] >= 0.9:
            report_lines.append("Performance: Excellent (AUROC >= 0.9)")
        elif metrics['auroc'] >= 0.8:
            report_lines.append("Performance: Good (AUROC >= 0.8)")
        elif metrics['auroc'] >= 0.7:
            report_lines.append("Performance: Fair (AUROC >= 0.7)")
        else:
            report_lines.append("Performance: Needs Improvement (AUROC < 0.7)")
    report_lines.append("")
    
    # Output files
    report_lines.append("OUTPUT FILES")
    report_lines.append("-" * 60)
    report_lines.append(f"Metrics JSON: {metrics_path}")
    report_lines.append(f"Heatmaps: {output_dir / 'heatmaps'}")
    report_lines.append(f"Overlays: {output_dir / 'overlays'}")
    report_lines.append("")
    
    report_lines.append("=" * 60)
    
    # Save report
    report_text = "\n".join(report_lines)
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)
    
    # Also print to console
    print(report_text)
    
    print(f"\n✨ Report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=str, required=True,
                        help="Path to metrics.json")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to results directory")
    
    args = parser.parse_args()
    
    generate_report(args.metrics, args.output_dir)

if __name__ == "__main__":
    main()

