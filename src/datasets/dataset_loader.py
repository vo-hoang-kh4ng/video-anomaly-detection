"""
Dataset Loaders for Video Anomaly Detection
Supports UCSD Ped2, Avenue, ShanghaiTech, and ComplexVAD datasets
"""

import cv2
import numpy as np
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Generator
import json
import glob
from abc import ABC, abstractmethod


class VideoAnomalyDataset(ABC):
    """Abstract base class for video anomaly datasets"""
    
    def __init__(self, dataset_path: str):
        """
        Initialize dataset
        
        Args:
            dataset_path: Path to dataset root directory
        """
        self.dataset_path = Path(dataset_path)
        self.videos = []
        self.ground_truth = {}
        self._load_dataset()
    
    @abstractmethod
    def _load_dataset(self):
        """Load dataset structure and ground truth"""
        pass
    
    @abstractmethod
    def get_video_frames(self, video_id: str) -> Generator[np.ndarray, None, None]:
        """
        Get frames from a video
        
        Args:
            video_id: Video identifier
            
        Yields:
            Video frames
        """
        pass
    
    @abstractmethod
    def get_ground_truth(self, video_id: str) -> List[bool]:
        """
        Get ground truth annotations for a video
        
        Args:
            video_id: Video identifier
            
        Returns:
            List of boolean values indicating anomaly per frame
        """
        pass
    
    def get_video_list(self) -> List[str]:
        """Get list of video IDs"""
        return self.videos.copy()
    
    def get_dataset_info(self) -> Dict:
        """Get dataset information"""
        return {
            'name': self.__class__.__name__,
            'path': str(self.dataset_path),
            'num_videos': len(self.videos),
            'total_frames': sum(len(self.get_ground_truth(vid)) for vid in self.videos),
            'anomaly_frames': sum(sum(self.get_ground_truth(vid)) for vid in self.videos)
        }


class UCSDPed2Dataset(VideoAnomalyDataset):
    """UCSD Pedestrian Dataset Ped2 loader"""
    
    def _load_dataset(self):
        """Load UCSD Ped2 dataset structure"""
        test_path = self.dataset_path / "Test"
        gt_path = self.dataset_path / "Test_gt"
        
        if not test_path.exists():
            raise FileNotFoundError(f"Test directory not found: {test_path}")
        
        # Find all test videos
        for video_dir in sorted(test_path.glob("Test*")):
            if video_dir.is_dir():
                video_id = video_dir.name
                self.videos.append(video_id)
                
                # Load ground truth if available
                gt_file = gt_path / f"{video_id}_gt.npy"
                if gt_file.exists():
                    gt_data = np.load(gt_file)
                    self.ground_truth[video_id] = gt_data.astype(bool).tolist()
                else:
                    # If no ground truth, assume all frames are normal
                    frame_count = len(list(video_dir.glob("*.tif")))
                    self.ground_truth[video_id] = [False] * frame_count
    
    def get_video_frames(self, video_id: str) -> Generator[np.ndarray, None, None]:
        """Get frames from UCSD Ped2 video"""
        video_path = self.dataset_path / "Test" / video_id
        
        # Get all frame files
        frame_files = sorted(video_path.glob("*.tif"))
        
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                yield frame
    
    def get_ground_truth(self, video_id: str) -> List[bool]:
        """Get ground truth for UCSD Ped2 video"""
        return self.ground_truth.get(video_id, [])


class AvenueDataset(VideoAnomalyDataset):
    """CUHK Avenue Dataset loader"""
    
    def _load_dataset(self):
        """Load Avenue dataset structure"""
        test_path = self.dataset_path / "testing_videos"
        gt_path = self.dataset_path / "ground_truth_demo"
        
        if not test_path.exists():
            raise FileNotFoundError(f"Testing videos directory not found: {test_path}")
        
        # Find all test videos
        for video_file in sorted(test_path.glob("*.avi")):
            video_id = video_file.stem
            self.videos.append(video_id)
            
            # Load ground truth
            gt_file = gt_path / f"{video_id}_label.mat"
            if gt_file.exists():
                # Load MATLAB file (requires scipy)
                try:
                    from scipy.io import loadmat
                    gt_data = loadmat(str(gt_file))
                    # Extract ground truth array (structure may vary)
                    gt_array = gt_data.get('volLabel', gt_data.get('gt', []))
                    if len(gt_array.shape) > 1:
                        gt_array = gt_array.flatten()
                    self.ground_truth[video_id] = (gt_array > 0).tolist()
                except ImportError:
                    print("Warning: scipy not available, cannot load .mat files")
                    self.ground_truth[video_id] = []
            else:
                self.ground_truth[video_id] = []
    
    def get_video_frames(self, video_id: str) -> Generator[np.ndarray, None, None]:
        """Get frames from Avenue video"""
        video_path = self.dataset_path / "testing_videos" / f"{video_id}.avi"
        
        cap = cv2.VideoCapture(str(video_path))
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
        finally:
            cap.release()
    
    def get_ground_truth(self, video_id: str) -> List[bool]:
        """Get ground truth for Avenue video"""
        return self.ground_truth.get(video_id, [])


class ShanghaiTechDataset(VideoAnomalyDataset):
    """ShanghaiTech Campus Dataset loader"""
    
    def _load_dataset(self):
        """Load ShanghaiTech dataset structure"""
        test_path = self.dataset_path / "testing" / "frames"
        gt_path = self.dataset_path / "testing" / "test_frame_mask"
        
        if not test_path.exists():
            raise FileNotFoundError(f"Testing frames directory not found: {test_path}")
        
        # Find all test videos
        for video_dir in sorted(test_path.glob("*")):
            if video_dir.is_dir():
                video_id = video_dir.name
                self.videos.append(video_id)
                
                # Load ground truth
                gt_dir = gt_path / video_id
                if gt_dir.exists():
                    gt_files = sorted(gt_dir.glob("*.jpg"))
                    gt_labels = []
                    
                    for gt_file in gt_files:
                        # Read ground truth mask
                        gt_mask = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)
                        # Check if there are any anomalous pixels
                        has_anomaly = np.any(gt_mask > 0) if gt_mask is not None else False
                        gt_labels.append(has_anomaly)
                    
                    self.ground_truth[video_id] = gt_labels
                else:
                    # Count frames and assume all normal
                    frame_count = len(list(video_dir.glob("*.jpg")))
                    self.ground_truth[video_id] = [False] * frame_count
    
    def get_video_frames(self, video_id: str) -> Generator[np.ndarray, None, None]:
        """Get frames from ShanghaiTech video"""
        video_path = self.dataset_path / "testing" / "frames" / video_id
        
        # Get all frame files
        frame_files = sorted(video_path.glob("*.jpg"))
        
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                yield frame
    
    def get_ground_truth(self, video_id: str) -> List[bool]:
        """Get ground truth for ShanghaiTech video"""
        return self.ground_truth.get(video_id, [])


class ComplexVADDataset(VideoAnomalyDataset):
    """ComplexVAD Dataset loader (when available)"""
    
    def _load_dataset(self):
        """Load ComplexVAD dataset structure"""
        # This is a placeholder for ComplexVAD dataset
        # Structure will depend on the actual dataset format when released
        
        videos_path = self.dataset_path / "videos"
        annotations_path = self.dataset_path / "annotations"
        
        if not videos_path.exists():
            print(f"Warning: ComplexVAD videos directory not found: {videos_path}")
            return
        
        # Look for video files
        for video_file in videos_path.glob("*.mp4"):
            video_id = video_file.stem
            self.videos.append(video_id)
            
            # Look for corresponding annotation file
            annotation_file = annotations_path / f"{video_id}.json"
            if annotation_file.exists():
                with open(annotation_file, 'r') as f:
                    annotations = json.load(f)
                
                # Extract frame-level annotations
                frame_labels = []
                for frame_data in annotations.get('frames', []):
                    has_anomaly = frame_data.get('anomaly', False)
                    frame_labels.append(has_anomaly)
                
                self.ground_truth[video_id] = frame_labels
            else:
                self.ground_truth[video_id] = []
    
    def get_video_frames(self, video_id: str) -> Generator[np.ndarray, None, None]:
        """Get frames from ComplexVAD video"""
        video_path = self.dataset_path / "videos" / f"{video_id}.mp4"
        
        cap = cv2.VideoCapture(str(video_path))
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
        finally:
            cap.release()
    
    def get_ground_truth(self, video_id: str) -> List[bool]:
        """Get ground truth for ComplexVAD video"""
        return self.ground_truth.get(video_id, [])


class DatasetFactory:
    """Factory for creating dataset loaders"""
    
    DATASETS = {
        'ucsd_ped2': UCSDPed2Dataset,
        'avenue': AvenueDataset,
        'shanghaitech': ShanghaiTechDataset,
        'complexvad': ComplexVADDataset
    }
    
    @classmethod
    def create_dataset(cls, dataset_name: str, dataset_path: str) -> VideoAnomalyDataset:
        """
        Create dataset loader
        
        Args:
            dataset_name: Name of dataset
            dataset_path: Path to dataset
            
        Returns:
            Dataset loader instance
        """
        if dataset_name.lower() not in cls.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(cls.DATASETS.keys())}")
        
        dataset_class = cls.DATASETS[dataset_name.lower()]
        return dataset_class(dataset_path)
    
    @classmethod
    def list_datasets(cls) -> List[str]:
        """Get list of supported datasets"""
        return list(cls.DATASETS.keys())


class DatasetEvaluator:
    """Evaluates anomaly detection performance on datasets"""
    
    def __init__(self, detector):
        """
        Initialize evaluator
        
        Args:
            detector: VideoAnomalyDetector instance
        """
        self.detector = detector
    
    def evaluate_video(self, dataset: VideoAnomalyDataset, video_id: str) -> Dict:
        """
        Evaluate detector on a single video
        
        Args:
            dataset: Dataset instance
            video_id: Video identifier
            
        Returns:
            Evaluation results
        """
        ground_truth = dataset.get_ground_truth(video_id)
        predictions = []
        frame_results = []
        
        # Process each frame
        for frame_id, frame in enumerate(dataset.get_video_frames(video_id)):
            result = self.detector.process_frame(frame, frame_id)
            frame_results.append(result)
            
            # Determine if frame is anomalous based on anomaly score
            has_anomaly = len(result['anomalies']) > 0
            max_severity = max([a['severity'] for a in result['anomalies']], default=0.0)
            
            predictions.append(has_anomaly or max_severity > 0.5)
        
        # Calculate metrics
        if len(ground_truth) == len(predictions):
            metrics = self._calculate_metrics(ground_truth, predictions)
        else:
            print(f"Warning: Ground truth length ({len(ground_truth)}) != predictions length ({len(predictions)})")
            metrics = {}
        
        return {
            'video_id': video_id,
            'metrics': metrics,
            'frame_results': frame_results,
            'ground_truth': ground_truth,
            'predictions': predictions
        }
    
    def evaluate_dataset(self, dataset: VideoAnomalyDataset) -> Dict:
        """
        Evaluate detector on entire dataset
        
        Args:
            dataset: Dataset instance
            
        Returns:
            Overall evaluation results
        """
        video_results = []
        all_gt = []
        all_pred = []
        
        for video_id in dataset.get_video_list():
            print(f"Evaluating video: {video_id}")
            result = self.evaluate_video(dataset, video_id)
            video_results.append(result)
            
            all_gt.extend(result['ground_truth'])
            all_pred.extend(result['predictions'])
        
        # Calculate overall metrics
        overall_metrics = self._calculate_metrics(all_gt, all_pred)
        
        return {
            'dataset_info': dataset.get_dataset_info(),
            'overall_metrics': overall_metrics,
            'video_results': video_results
        }
    
    def _calculate_metrics(self, ground_truth: List[bool], predictions: List[bool]) -> Dict:
        """Calculate evaluation metrics"""
        if not ground_truth or not predictions:
            return {}
        
        # Convert to numpy arrays
        gt = np.array(ground_truth)
        pred = np.array(predictions)
        
        # Calculate confusion matrix
        tp = np.sum((gt == True) & (pred == True))
        tn = np.sum((gt == False) & (pred == False))
        fp = np.sum((gt == False) & (pred == True))
        fn = np.sum((gt == True) & (pred == False))
        
        # Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }


if __name__ == "__main__":
    # Test dataset loaders
    print("Available datasets:", DatasetFactory.list_datasets())
    
    # Example usage (requires actual dataset)
    try:
        dataset = DatasetFactory.create_dataset('ucsd_ped2', 'data/UCSD_Ped2')
        print("Dataset info:", dataset.get_dataset_info())
        
        # Test loading a video
        if dataset.get_video_list():
            video_id = dataset.get_video_list()[0]
            print(f"Testing video: {video_id}")
            
            frame_count = 0
            for frame in dataset.get_video_frames(video_id):
                frame_count += 1
                if frame_count >= 5:  # Just test first 5 frames
                    break
            
            print(f"Loaded {frame_count} frames")
            print(f"Ground truth length: {len(dataset.get_ground_truth(video_id))}")
    
    except FileNotFoundError as e:
        print(f"Dataset not found: {e}")
        print("Please download and extract datasets to test this functionality.")
