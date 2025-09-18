"""
ByteTrack Implementation for Multi-Object Tracking
Adapted for person tracking in video anomaly detection
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import cv2


class KalmanFilter:
    """Simple Kalman Filter for object tracking"""
    
    def __init__(self):
        self.dt = 1.0
        # State: [x, y, vx, vy]
        self.x = np.zeros(4)
        self.P = np.eye(4) * 1000  # Covariance matrix
        
        # State transition matrix
        self.F = np.array([[1, 0, self.dt, 0],
                          [0, 1, 0, self.dt],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]])
        
        # Measurement matrix
        self.H = np.array([[1, 0, 0, 0],
                          [0, 1, 0, 0]])
        
        # Process noise
        self.Q = np.eye(4) * 0.1
        
        # Measurement noise
        self.R = np.eye(2) * 1
        
    def predict(self):
        """Predict next state"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]  # Return predicted position
    
    def update(self, measurement):
        """Update with measurement"""
        y = measurement - self.H @ self.x  # Innovation
        S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


class Track:
    """Individual track for an object"""
    
    def __init__(self, detection: Dict, track_id: int, frame_id: int):
        self.track_id = track_id
        self.kalman = KalmanFilter()
        
        # Initialize Kalman filter with detection
        center = detection['center']
        self.kalman.x[:2] = center
        
        # Track properties
        self.age = 0
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0
        
        # Track history for trajectory analysis
        self.history = []
        self.detections = []
        
        # Add initial detection
        self.add_detection(detection, frame_id)
        
        # Track state
        self.state = 'tentative'  # tentative, confirmed, deleted
        
    def add_detection(self, detection: Dict, frame_id: int):
        """Add detection to track history"""
        self.detections.append({
            'detection': detection,
            'frame_id': frame_id,
            'timestamp': frame_id  # Could be actual timestamp
        })
        self.history.append(detection['center'])
        
    def predict(self):
        """Predict next position"""
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.age += 1
        
        predicted_pos = self.kalman.predict()
        return predicted_pos
    
    def update(self, detection: Dict, frame_id: int):
        """Update track with new detection"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        
        # Update Kalman filter
        self.kalman.update(np.array(detection['center']))
        
        # Add to history
        self.add_detection(detection, frame_id)
        
        # Update state
        if self.state == 'tentative' and self.hits >= 3:
            self.state = 'confirmed'
    
    def mark_missed(self):
        """Mark track as missed"""
        if self.state == 'tentative':
            self.state = 'deleted'
        elif self.time_since_update > 30:  # Delete after 30 frames
            self.state = 'deleted'
    
    def get_current_bbox(self) -> Optional[List[int]]:
        """Get current bounding box estimate"""
        if not self.detections:
            return None
        return self.detections[-1]['detection']['bbox']
    
    def get_trajectory(self) -> List[Tuple[float, float]]:
        """Get trajectory as list of center points"""
        return self.history.copy()
    
    def get_velocity(self) -> Tuple[float, float]:
        """Calculate current velocity"""
        if len(self.history) < 2:
            return (0.0, 0.0)
        
        recent_points = self.history[-5:]  # Use last 5 points
        if len(recent_points) < 2:
            return (0.0, 0.0)
        
        # Calculate average velocity
        vx = (recent_points[-1][0] - recent_points[0][0]) / len(recent_points)
        vy = (recent_points[-1][1] - recent_points[0][1]) / len(recent_points)
        
        return (vx, vy)


class ByteTracker:
    """ByteTrack multi-object tracker"""
    
    def __init__(self, 
                 high_thresh: float = 0.6,
                 low_thresh: float = 0.1,
                 new_track_thresh: float = 0.7,
                 track_buffer: int = 30,
                 match_thresh: float = 0.8):
        """
        Initialize ByteTracker
        
        Args:
            high_thresh: High confidence threshold for first association
            low_thresh: Low confidence threshold for second association
            new_track_thresh: Threshold for creating new tracks
            track_buffer: Number of frames to keep lost tracks
            match_thresh: IoU threshold for matching
        """
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        
        self.tracks = []
        self.next_id = 1
        self.frame_id = 0
        
    def calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate IoU between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def associate_detections_to_tracks(self, detections: List[Dict], tracks: List[Track]) -> Tuple[List, List, List]:
        """Associate detections to tracks using IoU"""
        if not tracks:
            return [], list(range(len(detections))), []
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(detections), len(tracks)))
        for d, det in enumerate(detections):
            for t, track in enumerate(tracks):
                track_bbox = track.get_current_bbox()
                if track_bbox is not None:
                    iou_matrix[d, t] = self.calculate_iou(det['bbox'], track_bbox)
        
        # Simple greedy matching (could be improved with Hungarian algorithm)
        matched_indices = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(range(len(tracks)))
        
        # Find matches above threshold
        for d in range(len(detections)):
            for t in range(len(tracks)):
                if iou_matrix[d, t] > self.match_thresh:
                    matched_indices.append([d, t])
                    if d in unmatched_dets:
                        unmatched_dets.remove(d)
                    if t in unmatched_trks:
                        unmatched_trks.remove(t)
                    break
        
        return matched_indices, unmatched_dets, unmatched_trks
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detections from current frame
            
        Returns:
            List of tracked objects with track IDs
        """
        self.frame_id += 1
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Separate high and low confidence detections
        high_dets = [det for det in detections if det['confidence'] >= self.high_thresh]
        low_dets = [det for det in detections if self.low_thresh <= det['confidence'] < self.high_thresh]
        
        # First association with high confidence detections
        confirmed_tracks = [t for t in self.tracks if t.state == 'confirmed']
        matched, unmatched_dets, unmatched_trks = self.associate_detections_to_tracks(high_dets, confirmed_tracks)
        
        # Update matched tracks
        for m in matched:
            confirmed_tracks[m[1]].update(high_dets[m[0]], self.frame_id)
        
        # Second association with low confidence detections
        unmatched_confirmed_tracks = [confirmed_tracks[i] for i in unmatched_trks]
        matched_low, unmatched_dets_low, unmatched_trks_low = self.associate_detections_to_tracks(low_dets, unmatched_confirmed_tracks)
        
        # Update matched tracks from low confidence
        for m in matched_low:
            unmatched_confirmed_tracks[m[1]].update(low_dets[m[0]], self.frame_id)
        
        # Create new tracks from unmatched high confidence detections
        for i in unmatched_dets:
            if high_dets[i]['confidence'] >= self.new_track_thresh:
                new_track = Track(high_dets[i], self.next_id, self.frame_id)
                self.tracks.append(new_track)
                self.next_id += 1
        
        # Mark unmatched tracks as missed
        for track in self.tracks:
            if track.time_since_update > 0:
                track.mark_missed()
        
        # Remove deleted tracks
        self.tracks = [t for t in self.tracks if t.state != 'deleted']
        
        # Return current tracked objects
        tracked_objects = []
        for track in self.tracks:
            if track.state == 'confirmed' and track.time_since_update <= 1:
                bbox = track.get_current_bbox()
                if bbox is not None:
                    tracked_objects.append({
                        'track_id': track.track_id,
                        'bbox': bbox,
                        'center': track.history[-1] if track.history else [0, 0],
                        'confidence': track.detections[-1]['detection']['confidence'] if track.detections else 0.0,
                        'class_id': track.detections[-1]['detection']['class_id'] if track.detections else 0,
                        'velocity': track.get_velocity(),
                        'trajectory': track.get_trajectory(),
                        'age': track.age,
                        'hits': track.hits
                    })
        
        return tracked_objects
    
    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        """Get track by ID"""
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None
    
    def get_all_trajectories(self) -> Dict[int, List[Tuple[float, float]]]:
        """Get all track trajectories"""
        trajectories = {}
        for track in self.tracks:
            if track.state == 'confirmed':
                trajectories[track.track_id] = track.get_trajectory()
        return trajectories


if __name__ == "__main__":
    # Test the tracker
    tracker = ByteTracker()
    
    # Simulate some detections
    test_detections = [
        {'bbox': [100, 100, 150, 200], 'confidence': 0.8, 'center': [125, 150], 'class_id': 0},
        {'bbox': [200, 150, 250, 250], 'confidence': 0.7, 'center': [225, 200], 'class_id': 0}
    ]
    
    tracked = tracker.update(test_detections)
    print(f"Tracked objects: {len(tracked)}")
    for obj in tracked:
        print(f"Track ID: {obj['track_id']}, Center: {obj['center']}")
