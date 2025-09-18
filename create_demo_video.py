#!/usr/bin/env python3
"""
Create a simple demo video for testing the anomaly detection system
"""

import cv2
import numpy as np
import os

def create_demo_video(output_path="demo_video.mp4", duration=10, fps=30):
    """Create a simple demo video with moving objects"""
    
    # Video properties
    width, height = 640, 480
    total_frames = duration * fps
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating demo video: {output_path}")
    print(f"Duration: {duration}s, FPS: {fps}, Total frames: {total_frames}")
    
    for frame_num in range(total_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame.fill(50)  # Dark gray background
        
        # Add some static elements (background)
        cv2.rectangle(frame, (50, 50), (590, 430), (100, 100, 100), 2)  # Border
        cv2.putText(frame, "Demo Video for Anomaly Detection", (120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Normal moving object (person walking normally)
        normal_x = int(100 + (frame_num * 2) % 400)
        normal_y = 200
        cv2.circle(frame, (normal_x, normal_y), 20, (0, 255, 0), -1)  # Green circle
        cv2.putText(frame, "Normal", (normal_x-25, normal_y-30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Anomalous object (erratic movement after frame 150)
        if frame_num > 150:
            # Erratic zigzag movement
            anomaly_x = int(300 + 50 * np.sin(frame_num * 0.3))
            anomaly_y = int(300 + 30 * np.cos(frame_num * 0.5))
        else:
            # Normal movement initially
            anomaly_x = int(300 + (frame_num * 1.5) % 200)
            anomaly_y = 300
            
        cv2.circle(frame, (anomaly_x, anomaly_y), 20, (0, 0, 255), -1)  # Red circle
        cv2.putText(frame, "Anomaly" if frame_num > 150 else "Normal", 
                   (anomaly_x-30, anomaly_y-30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Fast moving object (speed anomaly)
        if frame_num > 200:
            fast_x = int((frame_num * 8) % width)
            fast_y = 150
            cv2.circle(frame, (fast_x, fast_y), 15, (255, 0, 255), -1)  # Magenta circle
            cv2.putText(frame, "Fast", (fast_x-15, fast_y-25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {frame_num+1}/{total_frames}", (10, height-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Write frame
        out.write(frame)
        
        # Progress indicator
        if (frame_num + 1) % 30 == 0:
            progress = (frame_num + 1) / total_frames * 100
            print(f"Progress: {progress:.1f}%")
    
    # Release everything
    out.release()
    print(f"✅ Demo video created successfully: {output_path}")
    print(f"📁 File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    create_demo_video()
