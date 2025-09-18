"""
YOLOv8 Object Detection Module
Handles object detection using YOLOv8 model with focus on person detection
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional
import torch


class YOLODetector:
    """YOLOv8-based object detector optimized for person detection in video streams"""
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_path: Path to YOLOv8 model weights
            confidence_threshold: Minimum confidence for detections
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # COCO class names - focus on person (class 0) and relevant objects
        self.target_classes = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
        self.class_names = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 
            5: 'bus', 7: 'truck', 15: 'cat', 16: 'dog'
        }
        
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a single frame
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of detection dictionaries with bbox, confidence, class_id
        """
        results = self.model(frame, conf=self.confidence_threshold, classes=self.target_classes)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    detection = {
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': self.class_names.get(class_id, f'class_{class_id}'),
                        'center': [(x1 + x2) / 2, (y1 + y2) / 2],
                        'area': (x2 - x1) * (y2 - y1)
                    }
                    detections.append(detection)
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detect objects in multiple frames
        
        Args:
            frames: List of input frames
            
        Returns:
            List of detection lists for each frame
        """
        all_detections = []
        for frame in frames:
            detections = self.detect(frame)
            all_detections.append(detections)
        return all_detections
    
    def visualize_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Frame with visualized detections
        """
        vis_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(vis_frame, (bbox[0], bbox[1] - label_size[1] - 10), 
                         (bbox[0] + label_size[0], bbox[1]), (0, 255, 0), -1)
            cv2.putText(vis_frame, label, (bbox[0], bbox[1] - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return vis_frame
    
    def filter_person_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Filter detections to keep only persons
        
        Args:
            detections: List of all detections
            
        Returns:
            List of person detections only
        """
        return [det for det in detections if det['class_id'] == 0]
    
    def get_detection_centers(self, detections: List[Dict]) -> List[Tuple[float, float]]:
        """
        Extract center points from detections
        
        Args:
            detections: List of detections
            
        Returns:
            List of (x, y) center coordinates
        """
        return [det['center'] for det in detections]


if __name__ == "__main__":
    # Test the detector
    detector = YOLODetector()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        detections = detector.detect(frame)
        vis_frame = detector.visualize_detections(frame, detections)
        
        cv2.imshow('YOLOv8 Detection', vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
