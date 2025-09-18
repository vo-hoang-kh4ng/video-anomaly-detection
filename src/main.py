"""
Main Video Anomaly Detection Pipeline
Integrates all components for real-time anomaly detection
"""

import cv2
import numpy as np
import argparse
import json
import os
from typing import List, Dict, Optional
import time
from pathlib import Path

from detection.yolo_detector import YOLODetector
from tracking.byte_tracker import ByteTracker
from scene_graph.scene_analyzer import SceneAnalyzer
from anomaly.anomaly_detector import ComplexVADDetector


class VideoAnomalyDetector:
    """Main class for video anomaly detection pipeline"""
    
    def __init__(self, 
                 yolo_model: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 output_dir: str = "output"):
        """
        Initialize the video anomaly detection pipeline
        
        Args:
            yolo_model: Path to YOLOv8 model
            confidence_threshold: Detection confidence threshold
            output_dir: Directory to save results
        """
        # Initialize components
        self.detector = YOLODetector(yolo_model, confidence_threshold)
        self.tracker = ByteTracker()
        self.scene_analyzer = SceneAnalyzer()
        self.anomaly_detector = ComplexVADDetector()
        
        # Output settings
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Processing statistics
        self.stats = {
            'frames_processed': 0,
            'total_detections': 0,
            'total_tracks': 0,
            'total_anomalies': 0,
            'processing_time': 0.0
        }
        
        # Results storage
        self.results = {
            'frames': [],
            'anomalies': [],
            'tracks': {},
            'statistics': {}
        }
    
    def process_frame(self, frame: np.ndarray, frame_id: int) -> Dict:
        """
        Process a single frame through the entire pipeline
        
        Args:
            frame: Input frame
            frame_id: Frame number
            
        Returns:
            Dictionary containing all processing results
        """
        start_time = time.time()
        
        # 1. Object Detection
        detections = self.detector.detect(frame)
        person_detections = self.detector.filter_person_detections(detections)
        
        # 2. Object Tracking
        tracked_objects = self.tracker.update(person_detections)
        
        # 3. Scene Graph Generation
        scene_graph = self.scene_analyzer.generate_scene_graph(tracked_objects, frame_id)
        
        # 4. Anomaly Detection
        frame_height, frame_width = frame.shape[:2]
        anomalies = self.anomaly_detector.detect_anomalies(
            tracked_objects, scene_graph, frame_id, frame_width, frame_height
        )
        
        # 5. Generate summaries
        scene_summary = self.scene_analyzer.get_scene_summary(scene_graph)
        anomaly_summary = self.anomaly_detector.get_anomaly_summary(frame_id)
        
        processing_time = time.time() - start_time
        
        # Update statistics
        self.stats['frames_processed'] += 1
        self.stats['total_detections'] += len(detections)
        self.stats['total_tracks'] = len(self.tracker.tracks)
        self.stats['total_anomalies'] += len(anomalies)
        self.stats['processing_time'] += processing_time
        
        # Prepare frame results
        frame_result = {
            'frame_id': frame_id,
            'detections': detections,
            'tracked_objects': tracked_objects,
            'scene_summary': scene_summary,
            'anomalies': [
                {
                    'type': a.pattern_type,
                    'severity': a.severity,
                    'description': a.description,
                    'participants': a.participants,
                    'location': a.location,
                    'confidence': a.confidence
                } for a in anomalies
            ],
            'anomaly_summary': anomaly_summary,
            'processing_time': processing_time
        }
        
        return frame_result
    
    def visualize_results(self, frame: np.ndarray, frame_result: Dict) -> np.ndarray:
        """
        Visualize detection and anomaly results on frame
        
        Args:
            frame: Original frame
            frame_result: Processing results
            
        Returns:
            Annotated frame
        """
        vis_frame = frame.copy()
        height, width = frame.shape[:2]
        
        # Debug info
        num_objects = len(frame_result.get('tracked_objects', []))
        num_detections = len(frame_result.get('detections', []))
        frame_id = frame_result.get('frame_id', 0)
        
        # Always draw frame info for debugging
        cv2.putText(vis_frame, f"Frame: {frame_id}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Objects: {num_objects}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Detections: {num_detections}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add processing timestamp
        cv2.putText(vis_frame, "PROCESSED BY ANOMALY DETECTION", (10, height-40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(vis_frame, f"Processing Time: {frame_result.get('processing_time', 0)*1000:.1f}ms", (10, height-15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Add a colored border to make it obvious this is processed
        cv2.rectangle(vis_frame, (0, 0), (width-1, height-1), (0, 255, 0), 3)
        
        # Add demo annotations if no real detections (for demo purposes)
        if num_objects == 0 and num_detections == 0:
            # Add fake bounding boxes for demo
            demo_boxes = [
                (100, 150, 200, 300),  # x1, y1, x2, y2
                (300, 180, 400, 320),
                (450, 200, 550, 350)
            ]
            
            for i, (x1, y1, x2, y2) in enumerate(demo_boxes):
                if x2 < width and y2 < height:  # Make sure box is within frame
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(vis_frame, f"DEMO ID: {i+1}", (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            cv2.putText(vis_frame, "DEMO MODE - No real detections found", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # Draw raw detections if no tracked objects
        if num_objects == 0 and num_detections > 0:
            for i, detection in enumerate(frame_result.get('detections', [])):
                if hasattr(detection, 'boxes') and detection.boxes is not None:
                    for box in detection.boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        
                        # Draw bounding box
                        cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(vis_frame, f"Det: {conf:.2f}", (int(x1), int(y1) - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw tracked objects
        for obj in frame_result.get('tracked_objects', []):
            bbox = obj['bbox']
            track_id = obj['track_id']
            
            # Choose color based on whether object is involved in anomaly
            involved_in_anomaly = any(track_id in anomaly['participants'] 
                                    for anomaly in frame_result.get('anomalies', []))
            color = (0, 0, 255) if involved_in_anomaly else (0, 255, 0)  # Red if anomalous, green otherwise
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw track ID
            cv2.putText(vis_frame, f"ID: {track_id}", (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw trajectory
            trajectory = obj.get('trajectory', [])
            if len(trajectory) > 1:
                points = [(int(p[0]), int(p[1])) for p in trajectory[-20:]]  # Last 20 points
                for i in range(1, len(points)):
                    cv2.line(vis_frame, points[i-1], points[i], color, 1)
        
        # Draw anomalies
        for anomaly in frame_result['anomalies']:
            location = anomaly['location']
            severity = anomaly['severity']
            
            # Draw anomaly marker
            center = (int(location[0]), int(location[1]))
            radius = int(20 + severity * 30)  # Size based on severity
            
            # Color based on severity: yellow -> orange -> red
            if severity < 0.3:
                color = (0, 255, 255)  # Yellow
            elif severity < 0.7:
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 0, 255)    # Red
            
            cv2.circle(vis_frame, center, radius, color, 2)
            cv2.circle(vis_frame, center, 3, color, -1)
            
            # Draw anomaly type
            cv2.putText(vis_frame, anomaly['type'], (center[0] - 30, center[1] - radius - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw statistics
        stats_text = [
            f"Frame: {frame_result['frame_id']}",
            f"Objects: {len(frame_result['tracked_objects'])}",
            f"Anomalies: {len(frame_result['anomalies'])}",
            f"Max Severity: {frame_result['anomaly_summary']['max_severity']:.2f}",
            f"Processing: {frame_result['processing_time']*1000:.1f}ms"
        ]
        
        for i, text in enumerate(stats_text):
            cv2.putText(vis_frame, text, (10, 30 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame
    
    def process_video(self, video_path: str, output_video: Optional[str] = None, 
                     save_results: bool = True, display: bool = False) -> Dict:
        """
        Process entire video file
        
        Args:
            video_path: Path to input video
            output_video: Path to save annotated video (optional)
            save_results: Whether to save JSON results
            display: Whether to display video during processing
            
        Returns:
            Complete processing results
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
        
        # Setup video writer if output requested
        writer = None
        if output_video:
            # Try different codecs for better compatibility
            fourcc_options = [
                ('mp4v', '.mp4'),
                ('XVID', '.avi'), 
                ('MJPG', '.avi'),
                ('avc1', '.mp4'),
                ('H264', '.mp4')
            ]
            
            for fourcc_code, ext in fourcc_options:
                try:
                    # Ensure output file has correct extension
                    if not output_video.endswith(ext):
                        output_video_with_ext = output_video.rsplit('.', 1)[0] + ext
                    else:
                        output_video_with_ext = output_video
                    
                    fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
                    writer = cv2.VideoWriter(output_video_with_ext, fourcc, fps, (width, height))
                    
                    if writer.isOpened():
                        print(f"Using codec: {fourcc_code} with extension: {ext}")
                        # Update output_video path
                        output_video = output_video_with_ext
                        break
                    else:
                        writer.release()
                        writer = None
                except Exception as e:
                    print(f"Failed to create writer with {fourcc_code}: {e}")
                    continue
            
            if writer is None:
                print("Warning: Could not create video writer, output video will not be saved")
        
        frame_id = 0
        all_results = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                frame_result = self.process_frame(frame, frame_id)
                all_results.append(frame_result)
                
                # Visualize results
                vis_frame = self.visualize_results(frame, frame_result)
                
                # Save to video if requested
                if writer and writer.isOpened():
                    # Ensure frame has correct dimensions
                    if vis_frame.shape[:2] == (height, width):
                        writer.write(vis_frame)
                    else:
                        # Resize frame if dimensions don't match
                        vis_frame_resized = cv2.resize(vis_frame, (width, height))
                        writer.write(vis_frame_resized)
                
                # Display if requested
                if display:
                    cv2.imshow('Anomaly Detection', vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Progress update
                if frame_id % 30 == 0:
                    progress = (frame_id / total_frames) * 100
                    avg_time = self.stats['processing_time'] / max(1, self.stats['frames_processed'])
                    print(f"Progress: {progress:.1f}% - Avg processing time: {avg_time*1000:.1f}ms/frame")
                
                frame_id += 1
        
        finally:
            cap.release()
            if writer:
                writer.release()
                # Verify output video was created and has content
                if output_video and os.path.exists(output_video):
                    file_size = os.path.getsize(output_video)
                    print(f"Output video created: {output_video} ({file_size} bytes)")
                    if file_size < 1000:  # Less than 1KB indicates problem
                        print("Warning: Output video file is very small, may be corrupted")
                else:
                    print("Warning: Output video file was not created")
            if display:
                cv2.destroyAllWindows()
        
        # Compile final results
        final_results = {
            'video_info': {
                'path': video_path,
                'width': width,
                'height': height,
                'fps': fps,
                'total_frames': total_frames
            },
            'processing_stats': self.stats.copy(),
            'frames': all_results,
            'summary': {
                'total_anomalies': sum(len(f['anomalies']) for f in all_results),
                'anomaly_frames': len([f for f in all_results if f['anomalies']]),
                'max_severity': max([f['anomaly_summary']['max_severity'] for f in all_results], default=0.0),
                'avg_objects_per_frame': sum(len(f['tracked_objects']) for f in all_results) / len(all_results) if all_results else 0
            }
        }
        
        # Save results to JSON
        if save_results:
            results_path = self.output_dir / f"results_{Path(video_path).stem}.json"
            with open(results_path, 'w') as f:
                json.dump(final_results, f, indent=2)
            print(f"Results saved to: {results_path}")
        
        return final_results
    
    def process_webcam(self, camera_id: int = 0, display: bool = True):
        """
        Process live webcam feed
        
        Args:
            camera_id: Camera device ID
            display: Whether to display video
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open camera: {camera_id}")
        
        print("Starting webcam processing. Press 'q' to quit.")
        
        frame_id = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                frame_result = self.process_frame(frame, frame_id)
                
                # Visualize results
                vis_frame = self.visualize_results(frame, frame_result)
                
                # Display
                if display:
                    cv2.imshow('Live Anomaly Detection', vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_id += 1
        
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Video Anomaly Detection System')
    parser.add_argument('--input', type=str, help='Input video path (or "webcam" for live feed)')
    parser.add_argument('--output', type=str, help='Output video path')
    parser.add_argument('--output-dir', type=str, default='output', help='Output directory')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='YOLOv8 model path')
    parser.add_argument('--confidence', type=float, default=0.5, help='Detection confidence threshold')
    parser.add_argument('--display', action='store_true', help='Display video during processing')
    parser.add_argument('--no-save', action='store_true', help='Do not save results')
    
    args = parser.parse_args()
    
    if not args.input:
        print("Please specify input video with --input or use --input webcam for live feed")
        return
    
    # Initialize detector
    detector = VideoAnomalyDetector(
        yolo_model=args.model,
        confidence_threshold=args.confidence,
        output_dir=args.output_dir
    )
    
    # Process input
    if args.input.lower() == 'webcam':
        detector.process_webcam(display=args.display)
    else:
        results = detector.process_video(
            video_path=args.input,
            output_video=args.output,
            save_results=not args.no_save,
            display=args.display
        )
        
        # Print summary
        print("\n=== Processing Summary ===")
        print(f"Total frames processed: {results['processing_stats']['frames_processed']}")
        print(f"Total anomalies detected: {results['summary']['total_anomalies']}")
        print(f"Frames with anomalies: {results['summary']['anomaly_frames']}")
        print(f"Maximum severity: {results['summary']['max_severity']:.2f}")
        print(f"Average processing time: {results['processing_stats']['processing_time']/results['processing_stats']['frames_processed']*1000:.1f}ms/frame")


if __name__ == "__main__":
    main()
