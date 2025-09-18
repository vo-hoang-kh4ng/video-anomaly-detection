#!/usr/bin/env python3
"""
Test with a real video or create a more realistic test
"""

import cv2
import numpy as np
import requests
import os
import sys
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from main import VideoAnomalyDetector

def test_yolo_detection():
    """Test YOLO detection with different inputs"""
    
    print("🧪 Testing YOLO Detection Capabilities")
    print("=" * 50)
    
    # Initialize detector
    detector = VideoAnomalyDetector()
    
    # Test 1: Create a simple test image with clear shapes
    print("1. Testing with synthetic image...")
    
    # Create a more realistic test image
    test_img = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray background
    
    # Add some realistic shapes that might be detected as persons
    # Large rectangular shape (person-like)
    cv2.rectangle(test_img, (200, 150), (280, 350), (100, 150, 200), -1)  # Body
    cv2.circle(test_img, (240, 130), 25, (120, 170, 220), -1)  # Head
    
    # Another person-like shape
    cv2.rectangle(test_img, (400, 180), (460, 380), (80, 120, 180), -1)  # Body
    cv2.circle(test_img, (430, 160), 20, (100, 150, 200), -1)  # Head
    
    # Test detection on this image
    frame_result = detector.process_frame(test_img, 0)
    
    print(f"   Detections: {len(frame_result.get('detections', []))}")
    print(f"   Tracked objects: {len(frame_result.get('tracked_objects', []))}")
    
    # Visualize and save result
    vis_frame = detector.visualize_results(test_img, frame_result)
    cv2.imwrite("test_detection.jpg", vis_frame)
    print(f"   Saved visualization: test_detection.jpg")
    
    # Test 2: Try to download a sample video from internet
    print("\n2. Attempting to create better test video...")
    
    # Create a video with more realistic movement patterns
    create_realistic_test_video()
    
    # Test 3: Process the new video
    if os.path.exists("realistic_test.mp4"):
        print("\n3. Testing with realistic video...")
        
        results = detector.process_video(
            video_path="realistic_test.mp4",
            output_video="realistic_output.mp4",
            save_results=False,
            display=False
        )
        
        print(f"   Total detections: {results['processing_stats']['total_detections']}")
        print(f"   Frames processed: {results['processing_stats']['frames_processed']}")
        
        if os.path.exists("realistic_output.mp4"):
            file_size = os.path.getsize("realistic_output.mp4")
            print(f"   Output video: realistic_output.mp4 ({file_size} bytes)")

def create_realistic_test_video():
    """Create a more realistic test video"""
    
    output_path = "realistic_test.mp4"
    width, height = 640, 480
    fps = 30
    duration = 3  # 3 seconds
    total_frames = duration * fps
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"   Creating realistic test video: {output_path}")
    
    for frame_num in range(total_frames):
        # Create more realistic background
        frame = np.random.randint(50, 100, (height, width, 3), dtype=np.uint8)
        
        # Add noise for texture
        noise = np.random.randint(-20, 20, (height, width, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Create more person-like shapes with better proportions
        # Person 1 - Moving horizontally
        x1 = int(50 + (frame_num * 4) % (width - 150))
        y1 = 200
        
        # More realistic person shape
        # Body (torso)
        cv2.rectangle(frame, (x1 + 15, y1), (x1 + 45, y1 + 80), (120, 100, 80), -1)
        # Head
        cv2.circle(frame, (x1 + 30, y1 - 20), 18, (150, 130, 110), -1)
        # Arms
        cv2.rectangle(frame, (x1, y1 + 10), (x1 + 60, y1 + 25), (100, 80, 60), -1)
        # Legs
        cv2.rectangle(frame, (x1 + 18, y1 + 80), (x1 + 27, y1 + 140), (80, 60, 40), -1)
        cv2.rectangle(frame, (x1 + 33, y1 + 80), (x1 + 42, y1 + 140), (80, 60, 40), -1)
        
        # Person 2 - Stationary with slight movement
        x2 = int(400 + 10 * np.sin(frame_num * 0.2))
        y2 = 180
        
        # Body
        cv2.rectangle(frame, (x2 + 10, y2), (x2 + 35, y2 + 90), (100, 120, 140), -1)
        # Head
        cv2.circle(frame, (x2 + 22, y2 - 15), 15, (130, 150, 170), -1)
        # Arms
        cv2.rectangle(frame, (x2 - 5, y2 + 15), (x2 + 50, y2 + 30), (80, 100, 120), -1)
        # Legs
        cv2.rectangle(frame, (x2 + 13, y2 + 90), (x2 + 20, y2 + 150), (70, 90, 110), -1)
        cv2.rectangle(frame, (x2 + 25, y2 + 90), (x2 + 32, y2 + 150), (70, 90, 110), -1)
        
        # Add some background elements for context
        cv2.rectangle(frame, (0, height-30), (width, height), (60, 60, 60), -1)  # Ground
        
        # Add some lighting effects
        overlay = frame.copy()
        cv2.circle(overlay, (width//2, 100), 200, (255, 255, 255), -1)
        frame = cv2.addWeighted(frame, 0.9, overlay, 0.1, 0)
        
        out.write(frame)
    
    out.release()
    print(f"   ✅ Created: {output_path}")

if __name__ == "__main__":
    test_yolo_detection()
