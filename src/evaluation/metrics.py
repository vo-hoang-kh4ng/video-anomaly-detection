"""
Evaluation Metrics for Video Anomaly Detection
Implements various metrics for evaluating anomaly detection performance
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import json
from pathlib import Path


class AnomalyMetrics:
    """Comprehensive metrics for anomaly detection evaluation"""
    
    def __init__(self):
        """Initialize metrics calculator"""
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics"""
        self.all_scores = []
        self.all_labels = []
        self.frame_level_scores = []
        self.frame_level_labels = []
    
    def add_video_results(self, scores: List[float], labels: List[bool]):
        """
        Add results from a video
        
        Args:
            scores: Anomaly scores per frame
            labels: Ground truth labels per frame
        """
        self.frame_level_scores.extend(scores)
        self.frame_level_labels.extend(labels)
        
        # Video-level score (max score in video)
        video_score = max(scores) if scores else 0.0
        video_label = any(labels) if labels else False
        
        self.all_scores.append(video_score)
        self.all_labels.append(video_label)
    
    def calculate_frame_level_metrics(self, threshold: float = 0.5) -> Dict:
        """
        Calculate frame-level metrics
        
        Args:
            threshold: Decision threshold
            
        Returns:
            Dictionary of metrics
        """
        if not self.frame_level_scores:
            return {}
        
        scores = np.array(self.frame_level_scores)
        labels = np.array(self.frame_level_labels, dtype=bool)
        predictions = scores > threshold
        
        return self._calculate_classification_metrics(labels, predictions, scores)
    
    def calculate_video_level_metrics(self, threshold: float = 0.5) -> Dict:
        """
        Calculate video-level metrics
        
        Args:
            threshold: Decision threshold
            
        Returns:
            Dictionary of metrics
        """
        if not self.all_scores:
            return {}
        
        scores = np.array(self.all_scores)
        labels = np.array(self.all_labels, dtype=bool)
        predictions = scores > threshold
        
        return self._calculate_classification_metrics(labels, predictions, scores)
    
    def _calculate_classification_metrics(self, labels: np.ndarray, 
                                        predictions: np.ndarray, 
                                        scores: np.ndarray) -> Dict:
        """Calculate classification metrics"""
        # Confusion matrix
        tp = np.sum((labels == True) & (predictions == True))
        tn = np.sum((labels == False) & (predictions == False))
        fp = np.sum((labels == False) & (predictions == True))
        fn = np.sum((labels == True) & (predictions == False))
        
        # Basic metrics
        accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # ROC AUC
        if len(np.unique(labels)) > 1:
            fpr, tpr, _ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)
            
            # PR AUC
            precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
            pr_auc = auc(recall_curve, precision_curve)
        else:
            roc_auc = 0.0
            pr_auc = 0.0
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'specificity': float(specificity),
            'f1_score': float(f1_score),
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'total_samples': len(labels),
            'positive_samples': int(np.sum(labels)),
            'negative_samples': int(np.sum(~labels))
        }
    
    def find_optimal_threshold(self, metric: str = 'f1') -> Tuple[float, float]:
        """
        Find optimal threshold based on specified metric
        
        Args:
            metric: Metric to optimize ('f1', 'precision', 'recall', 'accuracy')
            
        Returns:
            Tuple of (optimal_threshold, best_metric_value)
        """
        if not self.frame_level_scores:
            return 0.5, 0.0
        
        scores = np.array(self.frame_level_scores)
        labels = np.array(self.frame_level_labels, dtype=bool)
        
        # Test different thresholds
        thresholds = np.linspace(0, 1, 101)
        best_threshold = 0.5
        best_value = 0.0
        
        for threshold in thresholds:
            predictions = scores > threshold
            metrics = self._calculate_classification_metrics(labels, predictions, scores)
            
            current_value = metrics.get(metric, 0.0)
            if current_value > best_value:
                best_value = current_value
                best_threshold = threshold
        
        return best_threshold, best_value
    
    def plot_roc_curve(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot ROC curve
        
        Args:
            save_path: Path to save plot
            
        Returns:
            Matplotlib figure
        """
        if not self.frame_level_scores:
            return None
        
        scores = np.array(self.frame_level_scores)
        labels = np.array(self.frame_level_labels, dtype=bool)
        
        if len(np.unique(labels)) <= 1:
            print("Cannot plot ROC curve: only one class present")
            return None
        
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_precision_recall_curve(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot Precision-Recall curve
        
        Args:
            save_path: Path to save plot
            
        Returns:
            Matplotlib figure
        """
        if not self.frame_level_scores:
            return None
        
        scores = np.array(self.frame_level_scores)
        labels = np.array(self.frame_level_labels, dtype=bool)
        
        if len(np.unique(labels)) <= 1:
            print("Cannot plot PR curve: only one class present")
            return None
        
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_threshold_analysis(self, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot metrics vs threshold
        
        Args:
            save_path: Path to save plot
            
        Returns:
            Matplotlib figure
        """
        if not self.frame_level_scores:
            return None
        
        scores = np.array(self.frame_level_scores)
        labels = np.array(self.frame_level_labels, dtype=bool)
        
        thresholds = np.linspace(0, 1, 101)
        metrics_data = {
            'precision': [],
            'recall': [],
            'f1_score': [],
            'accuracy': []
        }
        
        for threshold in thresholds:
            predictions = scores > threshold
            metrics = self._calculate_classification_metrics(labels, predictions, scores)
            
            for metric_name in metrics_data.keys():
                metrics_data[metric_name].append(metrics.get(metric_name, 0.0))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for metric_name, values in metrics_data.items():
            ax.plot(thresholds, values, label=metric_name.capitalize(), linewidth=2)
        
        ax.set_xlabel('Threshold')
        ax.set_ylabel('Metric Value')
        ax.set_title('Metrics vs Threshold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_report(self, output_dir: str, dataset_name: str = "Unknown"):
        """
        Generate comprehensive evaluation report
        
        Args:
            output_dir: Directory to save report
            dataset_name: Name of evaluated dataset
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Calculate metrics
        optimal_threshold, optimal_f1 = self.find_optimal_threshold('f1')
        frame_metrics = self.calculate_frame_level_metrics(optimal_threshold)
        video_metrics = self.calculate_video_level_metrics(optimal_threshold)
        
        # Generate plots
        roc_fig = self.plot_roc_curve(str(output_path / 'roc_curve.png'))
        pr_fig = self.plot_precision_recall_curve(str(output_path / 'pr_curve.png'))
        threshold_fig = self.plot_threshold_analysis(str(output_path / 'threshold_analysis.png'))
        
        # Create report
        report = {
            'dataset': dataset_name,
            'evaluation_summary': {
                'total_frames': len(self.frame_level_scores),
                'total_videos': len(self.all_scores),
                'anomalous_frames': sum(self.frame_level_labels),
                'anomalous_videos': sum(self.all_labels),
                'optimal_threshold': float(optimal_threshold),
                'optimal_f1_score': float(optimal_f1)
            },
            'frame_level_metrics': frame_metrics,
            'video_level_metrics': video_metrics,
            'threshold_analysis': {
                'tested_range': [0.0, 1.0],
                'optimal_threshold': float(optimal_threshold),
                'optimal_metric': 'f1_score',
                'optimal_value': float(optimal_f1)
            }
        }
        
        # Save report
        with open(output_path / 'evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Generate markdown report
        self._generate_markdown_report(report, output_path / 'evaluation_report.md')
        
        # Close figures
        if roc_fig:
            plt.close(roc_fig)
        if pr_fig:
            plt.close(pr_fig)
        if threshold_fig:
            plt.close(threshold_fig)
        
        print(f"Evaluation report saved to: {output_path}")
        return report
    
    def _generate_markdown_report(self, report: Dict, output_path: Path):
        """Generate markdown evaluation report"""
        md_content = f"""# Video Anomaly Detection Evaluation Report

## Dataset: {report['dataset']}

### Summary
- **Total Frames**: {report['evaluation_summary']['total_frames']:,}
- **Total Videos**: {report['evaluation_summary']['total_videos']:,}
- **Anomalous Frames**: {report['evaluation_summary']['anomalous_frames']:,} ({report['evaluation_summary']['anomalous_frames']/max(1, report['evaluation_summary']['total_frames'])*100:.1f}%)
- **Anomalous Videos**: {report['evaluation_summary']['anomalous_videos']:,} ({report['evaluation_summary']['anomalous_videos']/max(1, report['evaluation_summary']['total_videos'])*100:.1f}%)
- **Optimal Threshold**: {report['evaluation_summary']['optimal_threshold']:.3f}

### Frame-Level Performance
| Metric | Value |
|--------|-------|
| **Accuracy** | {report['frame_level_metrics'].get('accuracy', 0):.3f} |
| **Precision** | {report['frame_level_metrics'].get('precision', 0):.3f} |
| **Recall** | {report['frame_level_metrics'].get('recall', 0):.3f} |
| **F1-Score** | {report['frame_level_metrics'].get('f1_score', 0):.3f} |
| **ROC AUC** | {report['frame_level_metrics'].get('roc_auc', 0):.3f} |
| **PR AUC** | {report['frame_level_metrics'].get('pr_auc', 0):.3f} |

### Video-Level Performance
| Metric | Value |
|--------|-------|
| **Accuracy** | {report['video_level_metrics'].get('accuracy', 0):.3f} |
| **Precision** | {report['video_level_metrics'].get('precision', 0):.3f} |
| **Recall** | {report['video_level_metrics'].get('recall', 0):.3f} |
| **F1-Score** | {report['video_level_metrics'].get('f1_score', 0):.3f} |
| **ROC AUC** | {report['video_level_metrics'].get('roc_auc', 0):.3f} |
| **PR AUC** | {report['video_level_metrics'].get('pr_auc', 0):.3f} |

### Confusion Matrix (Frame-Level)
|  | Predicted Normal | Predicted Anomaly |
|--|------------------|-------------------|
| **Actual Normal** | {report['frame_level_metrics'].get('true_negatives', 0):,} | {report['frame_level_metrics'].get('false_positives', 0):,} |
| **Actual Anomaly** | {report['frame_level_metrics'].get('false_negatives', 0):,} | {report['frame_level_metrics'].get('true_positives', 0):,} |

### Generated Plots
- ROC Curve: `roc_curve.png`
- Precision-Recall Curve: `pr_curve.png`
- Threshold Analysis: `threshold_analysis.png`

---
*Report generated by Video Anomaly Detection System*
"""
        
        with open(output_path, 'w') as f:
            f.write(md_content)


if __name__ == "__main__":
    # Test metrics calculation
    metrics = AnomalyMetrics()
    
    # Simulate some results
    import random
    random.seed(42)
    
    # Add some test data
    for _ in range(5):  # 5 videos
        scores = [random.random() for _ in range(100)]  # 100 frames per video
        labels = [random.choice([True, False]) for _ in range(100)]
        metrics.add_video_results(scores, labels)
    
    # Calculate metrics
    frame_metrics = metrics.calculate_frame_level_metrics()
    video_metrics = metrics.calculate_video_level_metrics()
    
    print("Frame-level metrics:")
    for key, value in frame_metrics.items():
        print(f"  {key}: {value}")
    
    print("\nVideo-level metrics:")
    for key, value in video_metrics.items():
        print(f"  {key}: {value}")
    
    # Find optimal threshold
    optimal_threshold, optimal_f1 = metrics.find_optimal_threshold()
    print(f"\nOptimal threshold: {optimal_threshold:.3f} (F1: {optimal_f1:.3f})")
    
    # Generate report
    metrics.generate_report("test_evaluation", "Test Dataset")
