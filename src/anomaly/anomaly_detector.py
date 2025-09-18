"""
Anomaly Detection Module
Combines multiple approaches for detecting abnormal behavior in video streams
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, deque
import math
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import pickle
import os


class AnomalyPattern:
    """Represents an anomaly pattern"""
    
    def __init__(self, pattern_type: str, severity: float, description: str, 
                 participants: List[int], location: Tuple[float, float], frame_id: int):
        self.pattern_type = pattern_type
        self.severity = severity  # 0.0 to 1.0
        self.description = description
        self.participants = participants  # Track IDs involved
        self.location = location  # Center of anomaly
        self.frame_id = frame_id
        self.confidence = 1.0
        
    def __repr__(self):
        return f"AnomalyPattern({self.pattern_type}, severity={self.severity:.2f}, frame={self.frame_id})"


class TrajectoryAnalyzer:
    """Analyzes trajectory patterns for anomaly detection"""
    
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.normal_patterns = []  # Store normal trajectory patterns
        
    def extract_trajectory_features(self, trajectory: List[Tuple[float, float]]) -> np.ndarray:
        """Extract features from trajectory"""
        if len(trajectory) < 3:
            return np.zeros(8)  # Return zero features for short trajectories
        
        features = []
        
        # 1. Total distance traveled
        total_distance = 0
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            total_distance += math.sqrt(dx*dx + dy*dy)
        features.append(total_distance)
        
        # 2. Average speed
        avg_speed = total_distance / len(trajectory) if len(trajectory) > 1 else 0
        features.append(avg_speed)
        
        # 3. Direction changes
        direction_changes = 0
        if len(trajectory) >= 3:
            for i in range(1, len(trajectory) - 1):
                v1 = (trajectory[i][0] - trajectory[i-1][0], trajectory[i][1] - trajectory[i-1][1])
                v2 = (trajectory[i+1][0] - trajectory[i][0], trajectory[i+1][1] - trajectory[i][1])
                
                if (v1[0]**2 + v1[1]**2) > 0 and (v2[0]**2 + v2[1]**2) > 0:
                    dot_product = v1[0]*v2[0] + v1[1]*v2[1]
                    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
                    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
                    
                    cos_angle = dot_product / (mag1 * mag2)
                    cos_angle = max(-1, min(1, cos_angle))
                    angle = math.acos(cos_angle)
                    
                    if angle > math.pi / 4:  # > 45 degrees
                        direction_changes += 1
        features.append(direction_changes)
        
        # 4. Trajectory straightness (ratio of direct distance to total distance)
        if len(trajectory) >= 2:
            direct_distance = math.sqrt(
                (trajectory[-1][0] - trajectory[0][0])**2 + 
                (trajectory[-1][1] - trajectory[0][1])**2
            )
            straightness = direct_distance / total_distance if total_distance > 0 else 0
        else:
            straightness = 1.0
        features.append(straightness)
        
        # 5. Bounding box area
        if trajectory:
            x_coords = [p[0] for p in trajectory]
            y_coords = [p[1] for p in trajectory]
            bbox_area = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
        else:
            bbox_area = 0
        features.append(bbox_area)
        
        # 6. Speed variance
        speeds = []
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            speed = math.sqrt(dx*dx + dy*dy)
            speeds.append(speed)
        speed_variance = np.var(speeds) if speeds else 0
        features.append(speed_variance)
        
        # 7. Looping behavior (returns to previous locations)
        loops = 0
        for i, point in enumerate(trajectory):
            for j in range(i + 5, len(trajectory)):  # Check points at least 5 steps ahead
                if j < len(trajectory):
                    distance = math.sqrt(
                        (point[0] - trajectory[j][0])**2 + 
                        (point[1] - trajectory[j][1])**2
                    )
                    if distance < 20:  # Close to previous location
                        loops += 1
                        break
        features.append(loops)
        
        # 8. Pause frequency (low movement periods)
        pauses = 0
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            movement = math.sqrt(dx*dx + dy*dy)
            if movement < 2:  # Very small movement
                pauses += 1
        features.append(pauses)
        
        return np.array(features)
    
    def is_trajectory_anomalous(self, trajectory: List[Tuple[float, float]], threshold: float = 2.0) -> Tuple[bool, float]:
        """Check if trajectory is anomalous based on learned patterns"""
        if len(trajectory) < 3:
            return False, 0.0
        
        features = self.extract_trajectory_features(trajectory)
        
        # Simple threshold-based detection (can be improved with ML models)
        anomaly_score = 0.0
        
        # Check for excessive direction changes
        if features[2] > 10:  # More than 10 direction changes
            anomaly_score += 0.3
        
        # Check for very low straightness (zigzag pattern)
        if features[3] < 0.3:
            anomaly_score += 0.2
        
        # Check for high speed variance (erratic speed)
        if features[5] > 100:
            anomaly_score += 0.2
        
        # Check for excessive looping
        if features[6] > 3:
            anomaly_score += 0.3
        
        # Check for very high or very low average speed
        if features[1] > 50 or (features[1] < 1 and len(trajectory) > 10):
            anomaly_score += 0.2
        
        return anomaly_score > threshold, anomaly_score


class InteractionAnalyzer:
    """Analyzes interactions between objects for anomaly detection"""
    
    def __init__(self):
        self.interaction_history = defaultdict(list)
        
    def analyze_object_interactions(self, tracked_objects: List[Dict], scene_graph) -> List[AnomalyPattern]:
        """Analyze interactions between objects for anomalies"""
        anomalies = []
        
        # Check for collision risks
        for relation in scene_graph.spatial_relations:
            if relation.relation_type == 'collision_risk':
                # High severity for potential collisions
                anomaly = AnomalyPattern(
                    pattern_type='collision_risk',
                    severity=0.9,
                    description=f'Collision risk between objects {relation.obj1_id} and {relation.obj2_id}',
                    participants=[relation.obj1_id, relation.obj2_id],
                    location=(0, 0),  # Will be updated with actual location
                    frame_id=scene_graph.frame_id
                )
                
                # Find actual location (center between objects)
                obj1 = next((obj for obj in tracked_objects if obj['track_id'] == relation.obj1_id), None)
                obj2 = next((obj for obj in tracked_objects if obj['track_id'] == relation.obj2_id), None)
                
                if obj1 and obj2:
                    center_x = (obj1['center'][0] + obj2['center'][0]) / 2
                    center_y = (obj1['center'][1] + obj2['center'][1]) / 2
                    anomaly.location = (center_x, center_y)
                
                anomalies.append(anomaly)
        
        # Check for unusual gatherings
        gatherings = [event for event in scene_graph.events if event.event_type == 'gathering']
        for gathering in gatherings:
            if len(gathering.participants) > 5:  # Large gathering
                # Calculate center of gathering
                centers = []
                for track_id in gathering.participants:
                    obj = next((obj for obj in tracked_objects if obj['track_id'] == track_id), None)
                    if obj:
                        centers.append(obj['center'])
                
                if centers:
                    avg_x = sum(c[0] for c in centers) / len(centers)
                    avg_y = sum(c[1] for c in centers) / len(centers)
                    
                    anomaly = AnomalyPattern(
                        pattern_type='large_gathering',
                        severity=0.6,
                        description=f'Large gathering of {len(gathering.participants)} objects',
                        participants=gathering.participants,
                        location=(avg_x, avg_y),
                        frame_id=scene_graph.frame_id
                    )
                    anomalies.append(anomaly)
        
        return anomalies


class ComplexVADDetector:
    """Main anomaly detector combining multiple approaches"""
    
    def __init__(self, 
                 trajectory_window: int = 30,
                 anomaly_threshold: float = 0.5,
                 temporal_window: int = 60):
        """
        Initialize ComplexVAD detector
        
        Args:
            trajectory_window: Number of frames to analyze for trajectory patterns
            anomaly_threshold: Threshold for anomaly detection
            temporal_window: Window size for temporal analysis
        """
        self.trajectory_analyzer = TrajectoryAnalyzer(trajectory_window)
        self.interaction_analyzer = InteractionAnalyzer()
        self.anomaly_threshold = anomaly_threshold
        self.temporal_window = temporal_window
        
        # History for temporal analysis
        self.anomaly_history = deque(maxlen=temporal_window)
        self.object_trajectories = defaultdict(lambda: deque(maxlen=trajectory_window))
        
        # Statistics for adaptive thresholding
        self.scene_statistics = {
            'avg_objects': 0,
            'avg_speed': 0,
            'common_patterns': []
        }
        
    def update_object_trajectories(self, tracked_objects: List[Dict]):
        """Update trajectory history for all tracked objects"""
        for obj in tracked_objects:
            track_id = obj['track_id']
            center = tuple(obj['center'])
            self.object_trajectories[track_id].append(center)
    
    def detect_trajectory_anomalies(self, tracked_objects: List[Dict]) -> List[AnomalyPattern]:
        """Detect anomalies based on trajectory analysis"""
        anomalies = []
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            trajectory = list(self.object_trajectories[track_id])
            
            if len(trajectory) >= 10:  # Need sufficient history
                is_anomalous, score = self.trajectory_analyzer.is_trajectory_anomalous(trajectory)
                
                if is_anomalous:
                    anomaly = AnomalyPattern(
                        pattern_type='trajectory_anomaly',
                        severity=min(score, 1.0),
                        description=f'Anomalous trajectory pattern for object {track_id}',
                        participants=[track_id],
                        location=tuple(obj['center']),
                        frame_id=0  # Will be set by caller
                    )
                    anomalies.append(anomaly)
        
        return anomalies
    
    def detect_speed_anomalies(self, tracked_objects: List[Dict]) -> List[AnomalyPattern]:
        """Detect speed-based anomalies"""
        anomalies = []
        
        for obj in tracked_objects:
            velocity = obj['velocity']
            speed = math.sqrt(velocity[0]**2 + velocity[1]**2)
            
            # Detect very high speed
            if speed > 60:  # Adjust threshold based on your scene
                anomaly = AnomalyPattern(
                    pattern_type='high_speed',
                    severity=min(speed / 60, 1.0),
                    description=f'Object {obj["track_id"]} moving at unusually high speed: {speed:.1f}',
                    participants=[obj['track_id']],
                    location=tuple(obj['center']),
                    frame_id=0
                )
                anomalies.append(anomaly)
            
            # Detect sudden speed changes
            if len(self.object_trajectories[obj['track_id']]) >= 5:
                recent_positions = list(self.object_trajectories[obj['track_id']])[-5:]
                speeds = []
                
                for i in range(1, len(recent_positions)):
                    dx = recent_positions[i][0] - recent_positions[i-1][0]
                    dy = recent_positions[i][1] - recent_positions[i-1][1]
                    frame_speed = math.sqrt(dx*dx + dy*dy)
                    speeds.append(frame_speed)
                
                if speeds:
                    speed_variance = np.var(speeds)
                    if speed_variance > 100:  # High speed variance
                        anomaly = AnomalyPattern(
                            pattern_type='erratic_speed',
                            severity=min(speed_variance / 200, 1.0),
                            description=f'Object {obj["track_id"]} showing erratic speed changes',
                            participants=[obj['track_id']],
                            location=tuple(obj['center']),
                            frame_id=0
                        )
                        anomalies.append(anomaly)
        
        return anomalies
    
    def detect_boundary_violations(self, tracked_objects: List[Dict], 
                                 frame_width: int, frame_height: int,
                                 restricted_zones: List[Dict] = None) -> List[AnomalyPattern]:
        """Detect objects in restricted areas or near boundaries"""
        anomalies = []
        
        if restricted_zones is None:
            restricted_zones = []
        
        for obj in tracked_objects:
            center = obj['center']
            
            # Check frame boundaries (objects too close to edges might be suspicious)
            margin = 20
            if (center[0] < margin or center[0] > frame_width - margin or
                center[1] < margin or center[1] > frame_height - margin):
                
                anomaly = AnomalyPattern(
                    pattern_type='boundary_proximity',
                    severity=0.3,
                    description=f'Object {obj["track_id"]} near frame boundary',
                    participants=[obj['track_id']],
                    location=tuple(center),
                    frame_id=0
                )
                anomalies.append(anomaly)
            
            # Check restricted zones
            for zone in restricted_zones:
                zone_x, zone_y, zone_w, zone_h = zone['bbox']
                if (zone_x <= center[0] <= zone_x + zone_w and
                    zone_y <= center[1] <= zone_y + zone_h):
                    
                    anomaly = AnomalyPattern(
                        pattern_type='restricted_zone_violation',
                        severity=0.8,
                        description=f'Object {obj["track_id"]} in restricted zone',
                        participants=[obj['track_id']],
                        location=tuple(center),
                        frame_id=0
                    )
                    anomalies.append(anomaly)
        
        return anomalies
    
    def detect_anomalies(self, tracked_objects: List[Dict], scene_graph, 
                        frame_id: int, frame_width: int = 640, frame_height: int = 480,
                        restricted_zones: List[Dict] = None) -> List[AnomalyPattern]:
        """
        Main anomaly detection method
        
        Args:
            tracked_objects: List of tracked objects
            scene_graph: Scene graph from scene analyzer
            frame_id: Current frame ID
            frame_width: Frame width for boundary detection
            frame_height: Frame height for boundary detection
            restricted_zones: List of restricted zone definitions
            
        Returns:
            List of detected anomaly patterns
        """
        # Update trajectories
        self.update_object_trajectories(tracked_objects)
        
        all_anomalies = []
        
        # 1. Trajectory-based anomalies
        trajectory_anomalies = self.detect_trajectory_anomalies(tracked_objects)
        for anomaly in trajectory_anomalies:
            anomaly.frame_id = frame_id
        all_anomalies.extend(trajectory_anomalies)
        
        # 2. Speed-based anomalies
        speed_anomalies = self.detect_speed_anomalies(tracked_objects)
        for anomaly in speed_anomalies:
            anomaly.frame_id = frame_id
        all_anomalies.extend(speed_anomalies)
        
        # 3. Interaction-based anomalies
        interaction_anomalies = self.interaction_analyzer.analyze_object_interactions(tracked_objects, scene_graph)
        all_anomalies.extend(interaction_anomalies)
        
        # 4. Boundary and zone violations
        boundary_anomalies = self.detect_boundary_violations(tracked_objects, frame_width, frame_height, restricted_zones)
        for anomaly in boundary_anomalies:
            anomaly.frame_id = frame_id
        all_anomalies.extend(boundary_anomalies)
        
        # 5. Temporal event-based anomalies
        for event in scene_graph.events:
            if event.event_type in ['sudden_stop', 'collision_risk']:
                # Calculate center location for event
                centers = []
                for track_id in event.participants:
                    obj = next((obj for obj in tracked_objects if obj['track_id'] == track_id), None)
                    if obj:
                        centers.append(obj['center'])
                
                if centers:
                    avg_x = sum(c[0] for c in centers) / len(centers)
                    avg_y = sum(c[1] for c in centers) / len(centers)
                    
                    severity = 0.7 if event.event_type == 'sudden_stop' else 0.9
                    anomaly = AnomalyPattern(
                        pattern_type=event.event_type,
                        severity=severity,
                        description=f'{event.event_type} detected',
                        participants=event.participants,
                        location=(avg_x, avg_y),
                        frame_id=frame_id
                    )
                    all_anomalies.append(anomaly)
        
        # Filter anomalies by threshold
        filtered_anomalies = [a for a in all_anomalies if a.severity >= self.anomaly_threshold]
        
        # Store in history
        self.anomaly_history.append({
            'frame_id': frame_id,
            'anomalies': filtered_anomalies,
            'total_objects': len(tracked_objects)
        })
        
        return filtered_anomalies
    
    def get_anomaly_summary(self, frame_id: int) -> Dict:
        """Get summary of anomalies for current frame"""
        current_anomalies = []
        if self.anomaly_history:
            current_frame_data = next((h for h in reversed(self.anomaly_history) if h['frame_id'] == frame_id), None)
            if current_frame_data:
                current_anomalies = current_frame_data['anomalies']
        
        summary = {
            'frame_id': frame_id,
            'total_anomalies': len(current_anomalies),
            'max_severity': max([a.severity for a in current_anomalies], default=0.0),
            'anomaly_types': defaultdict(int),
            'high_severity_count': 0
        }
        
        for anomaly in current_anomalies:
            summary['anomaly_types'][anomaly.pattern_type] += 1
            if anomaly.severity > 0.7:
                summary['high_severity_count'] += 1
        
        return summary
    
    def save_model(self, filepath: str):
        """Save the detector state"""
        model_data = {
            'scene_statistics': self.scene_statistics,
            'anomaly_threshold': self.anomaly_threshold
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath: str):
        """Load the detector state"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
                self.scene_statistics = model_data.get('scene_statistics', {})
                self.anomaly_threshold = model_data.get('anomaly_threshold', 0.5)


if __name__ == "__main__":
    # Test the anomaly detector
    detector = ComplexVADDetector()
    
    # Simulate tracked objects with anomalous behavior
    test_objects = [
        {
            'track_id': 1,
            'center': [100, 100],
            'bbox': [90, 80, 110, 120],
            'velocity': (50, 20),  # High speed
            'trajectory': [(90, 95), (95, 98), (100, 100)]
        }
    ]
    
    # Simulate scene graph (would come from SceneAnalyzer)
    class MockSceneGraph:
        def __init__(self):
            self.frame_id = 1
            self.events = []
            self.spatial_relations = []
    
    scene_graph = MockSceneGraph()
    anomalies = detector.detect_anomalies(test_objects, scene_graph, 1)
    
    print(f"Detected {len(anomalies)} anomalies:")
    for anomaly in anomalies:
        print(f"  {anomaly}")
    
    summary = detector.get_anomaly_summary(1)
    print(f"Anomaly Summary: {summary}")
