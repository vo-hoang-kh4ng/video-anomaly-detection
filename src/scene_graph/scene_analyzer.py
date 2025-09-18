"""
Scene Graph Generation and Temporal Analysis
Analyzes spatial and temporal relationships between tracked objects
"""

import numpy as np
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict, deque
import math


class SpatialRelation:
    """Represents spatial relationship between two objects"""
    
    def __init__(self, obj1_id: int, obj2_id: int, relation_type: str, distance: float, angle: float):
        self.obj1_id = obj1_id
        self.obj2_id = obj2_id
        self.relation_type = relation_type  # 'near', 'far', 'approaching', 'moving_away'
        self.distance = distance
        self.angle = angle  # Relative angle between objects
        
    def __repr__(self):
        return f"SpatialRelation({self.obj1_id}->{self.obj2_id}: {self.relation_type}, dist={self.distance:.2f})"


class TemporalEvent:
    """Represents a temporal event in the scene"""
    
    def __init__(self, event_type: str, participants: List[int], frame_id: int, confidence: float = 1.0):
        self.event_type = event_type  # 'collision', 'gathering', 'dispersing', 'loitering', 'sudden_stop'
        self.participants = participants  # List of track IDs involved
        self.frame_id = frame_id
        self.confidence = confidence
        self.duration = 1  # Will be updated for ongoing events
        
    def __repr__(self):
        return f"TemporalEvent({self.event_type}, participants={self.participants}, frame={self.frame_id})"


class SceneGraph:
    """Represents the scene at a specific frame"""
    
    def __init__(self, frame_id: int):
        self.frame_id = frame_id
        self.objects = {}  # track_id -> object info
        self.spatial_relations = []  # List of SpatialRelation objects
        self.events = []  # List of TemporalEvent objects
        
    def add_object(self, track_id: int, obj_info: Dict):
        """Add object to scene graph"""
        self.objects[track_id] = obj_info
        
    def add_spatial_relation(self, relation: SpatialRelation):
        """Add spatial relation to scene graph"""
        self.spatial_relations.append(relation)
        
    def add_event(self, event: TemporalEvent):
        """Add temporal event to scene graph"""
        self.events.append(event)


class SceneAnalyzer:
    """Analyzes scenes and generates scene graphs with temporal analysis"""
    
    def __init__(self, 
                 near_threshold: float = 100.0,
                 collision_threshold: float = 50.0,
                 loitering_threshold: int = 60,  # frames
                 sudden_stop_threshold: float = 5.0):  # velocity threshold
        """
        Initialize scene analyzer
        
        Args:
            near_threshold: Distance threshold for 'near' relationship
            collision_threshold: Distance threshold for collision detection
            loitering_threshold: Number of frames to consider loitering
            sudden_stop_threshold: Velocity threshold for sudden stop detection
        """
        self.near_threshold = near_threshold
        self.collision_threshold = collision_threshold
        self.loitering_threshold = loitering_threshold
        self.sudden_stop_threshold = sudden_stop_threshold
        
        # History for temporal analysis
        self.scene_history = deque(maxlen=100)  # Keep last 100 frames
        self.object_history = defaultdict(lambda: deque(maxlen=50))  # Per-object history
        self.ongoing_events = {}  # event_id -> event info
        
    def calculate_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two positions"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def calculate_angle(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Calculate angle from pos1 to pos2 in degrees"""
        dx = pos2[0] - pos1[0]
        dy = pos2[1] - pos1[1]
        return math.degrees(math.atan2(dy, dx))
    
    def analyze_spatial_relations(self, tracked_objects: List[Dict]) -> List[SpatialRelation]:
        """Analyze spatial relationships between objects"""
        relations = []
        
        for i, obj1 in enumerate(tracked_objects):
            for j, obj2 in enumerate(tracked_objects):
                if i >= j:  # Avoid duplicate pairs and self-comparison
                    continue
                
                pos1 = tuple(obj1['center'])
                pos2 = tuple(obj2['center'])
                distance = self.calculate_distance(pos1, pos2)
                angle = self.calculate_angle(pos1, pos2)
                
                # Determine relationship type
                if distance < self.collision_threshold:
                    relation_type = 'collision_risk'
                elif distance < self.near_threshold:
                    relation_type = 'near'
                else:
                    relation_type = 'far'
                
                # Check if objects are approaching or moving away
                if len(self.object_history[obj1['track_id']]) > 0 and len(self.object_history[obj2['track_id']]) > 0:
                    prev_pos1 = self.object_history[obj1['track_id']][-1]['center']
                    prev_pos2 = self.object_history[obj2['track_id']][-1]['center']
                    prev_distance = self.calculate_distance(prev_pos1, prev_pos2)
                    
                    if distance < prev_distance - 5:  # Approaching
                        relation_type = 'approaching'
                    elif distance > prev_distance + 5:  # Moving away
                        relation_type = 'moving_away'
                
                relation = SpatialRelation(obj1['track_id'], obj2['track_id'], relation_type, distance, angle)
                relations.append(relation)
        
        return relations
    
    def detect_temporal_events(self, tracked_objects: List[Dict], frame_id: int) -> List[TemporalEvent]:
        """Detect temporal events in the scene"""
        events = []
        
        # Update object history
        for obj in tracked_objects:
            self.object_history[obj['track_id']].append({
                'center': obj['center'],
                'velocity': obj['velocity'],
                'frame_id': frame_id
            })
        
        # Detect sudden stops
        for obj in tracked_objects:
            velocity_magnitude = math.sqrt(obj['velocity'][0]**2 + obj['velocity'][1]**2)
            
            # Check if object suddenly stopped
            if len(self.object_history[obj['track_id']]) > 5:
                recent_velocities = [
                    math.sqrt(h['velocity'][0]**2 + h['velocity'][1]**2) 
                    for h in list(self.object_history[obj['track_id']])[-5:]
                ]
                avg_recent_velocity = sum(recent_velocities) / len(recent_velocities)
                
                if avg_recent_velocity > 10 and velocity_magnitude < self.sudden_stop_threshold:
                    event = TemporalEvent('sudden_stop', [obj['track_id']], frame_id, 0.8)
                    events.append(event)
        
        # Detect loitering (staying in same area for too long)
        for obj in tracked_objects:
            if len(self.object_history[obj['track_id']]) >= self.loitering_threshold:
                positions = [h['center'] for h in self.object_history[obj['track_id']]]
                
                # Calculate variance in position
                x_positions = [pos[0] for pos in positions]
                y_positions = [pos[1] for pos in positions]
                x_var = np.var(x_positions)
                y_var = np.var(y_positions)
                
                # If variance is low, object is loitering
                if x_var < 100 and y_var < 100:  # Adjust thresholds as needed
                    event = TemporalEvent('loitering', [obj['track_id']], frame_id, 0.7)
                    events.append(event)
        
        # Detect gatherings (multiple objects in close proximity)
        close_objects = defaultdict(list)
        for i, obj1 in enumerate(tracked_objects):
            for j, obj2 in enumerate(tracked_objects):
                if i >= j:
                    continue
                
                distance = self.calculate_distance(obj1['center'], obj2['center'])
                if distance < self.near_threshold:
                    close_objects[obj1['track_id']].append(obj2['track_id'])
                    close_objects[obj2['track_id']].append(obj1['track_id'])
        
        # Find groups of 3 or more objects
        processed_groups = set()
        for track_id, nearby_ids in close_objects.items():
            if len(nearby_ids) >= 2:  # At least 2 other objects nearby
                group = set([track_id] + nearby_ids)
                group_tuple = tuple(sorted(group))
                
                if group_tuple not in processed_groups:
                    processed_groups.add(group_tuple)
                    event = TemporalEvent('gathering', list(group), frame_id, 0.6)
                    events.append(event)
        
        # Detect collisions or near-collisions
        for i, obj1 in enumerate(tracked_objects):
            for j, obj2 in enumerate(tracked_objects):
                if i >= j:
                    continue
                
                distance = self.calculate_distance(obj1['center'], obj2['center'])
                if distance < self.collision_threshold:
                    # Check if objects are moving towards each other
                    vel1 = obj1['velocity']
                    vel2 = obj2['velocity']
                    
                    # Calculate relative velocity
                    rel_vel = (vel1[0] - vel2[0], vel1[1] - vel2[1])
                    rel_speed = math.sqrt(rel_vel[0]**2 + rel_vel[1]**2)
                    
                    if rel_speed > 5:  # Objects moving relative to each other
                        event = TemporalEvent('collision_risk', [obj1['track_id'], obj2['track_id']], frame_id, 0.9)
                        events.append(event)
        
        return events
    
    def analyze_trajectory_anomalies(self, tracked_objects: List[Dict]) -> List[Dict]:
        """Analyze trajectories for anomalous patterns"""
        anomalies = []
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            trajectory = obj.get('trajectory', [])
            
            if len(trajectory) < 10:  # Need sufficient history
                continue
            
            # Analyze trajectory patterns
            anomaly_score = 0.0
            anomaly_reasons = []
            
            # Check for erratic movement (high direction changes)
            if len(trajectory) >= 5:
                direction_changes = 0
                for i in range(2, len(trajectory)):
                    if i >= len(trajectory) - 3:  # Use recent trajectory
                        break
                    
                    # Calculate direction vectors
                    dir1 = (trajectory[i][0] - trajectory[i-1][0], trajectory[i][1] - trajectory[i-1][1])
                    dir2 = (trajectory[i+1][0] - trajectory[i][0], trajectory[i+1][1] - trajectory[i][1])
                    
                    # Calculate angle between directions
                    if (dir1[0]**2 + dir1[1]**2) > 0 and (dir2[0]**2 + dir2[1]**2) > 0:
                        dot_product = dir1[0]*dir2[0] + dir1[1]*dir2[1]
                        mag1 = math.sqrt(dir1[0]**2 + dir1[1]**2)
                        mag2 = math.sqrt(dir2[0]**2 + dir2[1]**2)
                        
                        cos_angle = dot_product / (mag1 * mag2)
                        cos_angle = max(-1, min(1, cos_angle))  # Clamp to valid range
                        angle = math.acos(cos_angle)
                        
                        if angle > math.pi / 3:  # > 60 degrees
                            direction_changes += 1
                
                if direction_changes > 3:  # Too many direction changes
                    anomaly_score += 0.3
                    anomaly_reasons.append('erratic_movement')
            
            # Check for unusual speed patterns
            velocity = obj['velocity']
            speed = math.sqrt(velocity[0]**2 + velocity[1]**2)
            
            if speed > 50:  # Very fast movement
                anomaly_score += 0.4
                anomaly_reasons.append('high_speed')
            elif speed < 1 and len(trajectory) > 20:  # Stationary for too long
                anomaly_score += 0.2
                anomaly_reasons.append('stationary')
            
            # Check for boundary violations (if frame dimensions are known)
            # This would require frame dimensions to be passed in
            
            if anomaly_score > 0.3:  # Threshold for anomaly
                anomalies.append({
                    'track_id': track_id,
                    'anomaly_score': anomaly_score,
                    'reasons': anomaly_reasons,
                    'center': obj['center'],
                    'bbox': obj['bbox']
                })
        
        return anomalies
    
    def generate_scene_graph(self, tracked_objects: List[Dict], frame_id: int) -> SceneGraph:
        """Generate complete scene graph for current frame"""
        scene_graph = SceneGraph(frame_id)
        
        # Add objects to scene graph
        for obj in tracked_objects:
            scene_graph.add_object(obj['track_id'], obj)
        
        # Analyze spatial relations
        spatial_relations = self.analyze_spatial_relations(tracked_objects)
        for relation in spatial_relations:
            scene_graph.add_spatial_relation(relation)
        
        # Detect temporal events
        temporal_events = self.detect_temporal_events(tracked_objects, frame_id)
        for event in temporal_events:
            scene_graph.add_event(event)
        
        # Store scene graph in history
        self.scene_history.append(scene_graph)
        
        return scene_graph
    
    def get_scene_summary(self, scene_graph: SceneGraph) -> Dict:
        """Generate a summary of the scene"""
        summary = {
            'frame_id': scene_graph.frame_id,
            'num_objects': len(scene_graph.objects),
            'num_relations': len(scene_graph.spatial_relations),
            'num_events': len(scene_graph.events),
            'events_by_type': defaultdict(int),
            'relations_by_type': defaultdict(int),
            'anomaly_level': 0.0
        }
        
        # Count events by type
        for event in scene_graph.events:
            summary['events_by_type'][event.event_type] += 1
            
            # Increase anomaly level based on event type
            if event.event_type in ['collision_risk', 'sudden_stop']:
                summary['anomaly_level'] += 0.3
            elif event.event_type in ['loitering', 'gathering']:
                summary['anomaly_level'] += 0.1
        
        # Count relations by type
        for relation in scene_graph.spatial_relations:
            summary['relations_by_type'][relation.relation_type] += 1
            
            if relation.relation_type == 'collision_risk':
                summary['anomaly_level'] += 0.2
        
        # Normalize anomaly level
        summary['anomaly_level'] = min(1.0, summary['anomaly_level'])
        
        return summary


if __name__ == "__main__":
    # Test the scene analyzer
    analyzer = SceneAnalyzer()
    
    # Simulate tracked objects
    test_objects = [
        {
            'track_id': 1,
            'center': [100, 100],
            'bbox': [90, 80, 110, 120],
            'velocity': (2, 1),
            'trajectory': [(95, 98), (97, 99), (100, 100)]
        },
        {
            'track_id': 2,
            'center': [120, 110],
            'bbox': [110, 90, 130, 130],
            'velocity': (-1, 0),
            'trajectory': [(125, 110), (122, 110), (120, 110)]
        }
    ]
    
    scene_graph = analyzer.generate_scene_graph(test_objects, 1)
    summary = analyzer.get_scene_summary(scene_graph)
    
    print(f"Scene Summary: {summary}")
    print(f"Spatial Relations: {scene_graph.spatial_relations}")
    print(f"Events: {scene_graph.events}")
