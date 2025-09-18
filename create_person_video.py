#!/usr/bin/env python3
"""
Create a video with person-like shapes for better detection
"""

import cv2
import numpy as np
import os

def create_person_video(output_path="person_video.mp4", duration=5, fps=30):
    """Create a video with person-like shapes"""
    
    # Video properties
    width, height = 640, 480
    total_frames = duration * fps
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating person video: {output_path}")
    print(f"Duration: {duration}s, FPS: {fps}, Total frames: {total_frames}")
    
    for frame_num in range(total_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame.fill(40)  # Dark background
        
        # Add title
        cv2.putText(frame, "Person Detection Test Video", (150, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Create person-like shapes (rectangles that look like people)
        
        # Person 1 - Walking from left to right
        person1_x = int(50 + (frame_num * 3) % (width - 100))
        person1_y = 200
        
        # Body (rectangle)
        cv2.rectangle(frame, (person1_x, person1_y), (person1_x + 40, person1_y + 80), (100, 150, 200), -1)
        # Head (circle)
        cv2.circle(frame, (person1_x + 20, person1_y - 15), 15, (150, 180, 220), -1)
        # Arms
        cv2.rectangle(frame, (person1_x - 10, person1_y + 20), (person1_x + 50, person1_y + 30), (80, 120, 180), -1)
        # Legs
        cv2.rectangle(frame, (person1_x + 5, person1_y + 80), (person1_x + 15, person1_y + 120), (60, 100, 160), -1)
        cv2.rectangle(frame, (person1_x + 25, person1_y + 80), (person1_x + 35, person1_y + 120), (60, 100, 160), -1)
        
        # Person 2 - Standing and moving slightly
        person2_x = int(300 + 20 * np.sin(frame_num * 0.1))
        person2_y = 180
        
        # Body
        cv2.rectangle(frame, (person2_x, person2_y), (person2_x + 35, person2_y + 90), (80, 200, 120), -1)
        # Head
        cv2.circle(frame, (person2_x + 17, person2_y - 12), 12, (120, 220, 150), -1)
        # Arms
        cv2.rectangle(frame, (person2_x - 8, person2_y + 25), (person2_x + 43, person2_y + 35), (60, 180, 100), -1)
        # Legs
        cv2.rectangle(frame, (person2_x + 8, person2_y + 90), (person2_x + 16, person2_y + 130), (50, 150, 90), -1)
        cv2.rectangle(frame, (person2_x + 19, person2_y + 90), (person2_x + 27, person2_y + 130), (50, 150, 90), -1)
        
        # Person 3 - Moving in circle (anomalous behavior)
        if frame_num > 60:  # Start after 2 seconds
            angle = (frame_num - 60) * 0.15
            person3_x = int(450 + 50 * np.cos(angle))
            person3_y = int(250 + 30 * np.sin(angle))
            
            # Body
            cv2.rectangle(frame, (person3_x, person3_y), (person3_x + 30, person3_y + 70), (200, 100, 150), -1)
            # Head
            cv2.circle(frame, (person3_x + 15, person3_y - 10), 10, (220, 130, 180), -1)
            # Arms
            cv2.rectangle(frame, (person3_x - 5, person3_y + 15), (person3_x + 35, person3_y + 25), (180, 80, 130), -1)
            # Legs
            cv2.rectangle(frame, (person3_x + 5, person3_y + 70), (person3_x + 12, person3_y + 100), (160, 60, 110), -1)
            cv2.rectangle(frame, (person3_x + 18, person3_y + 70), (person3_x + 25, person3_y + 100), (160, 60, 110), -1)
        
        # Add some background elements
        cv2.rectangle(frame, (0, height-50), (width, height), (50, 50, 50), -1)  # Floor
        cv2.rectangle(frame, (100, 100), (120, height-50), (100, 100, 100), -1)  # Pillar
        cv2.rectangle(frame, (500, 120), (520, height-50), (100, 100, 100), -1)  # Pillar
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {frame_num+1}/{total_frames}", (10, height-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Write frame
        out.write(frame)
        
        # Progress indicator
        if (frame_num + 1) % 30 == 0:
            progress = (frame_num + 1) / total_frames * 100
            print(f"Progress: {progress:.1f}%")
    
    # Release everything
    out.release()
    print(f"✅ Person video created successfully: {output_path}")
    print(f"📁 File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    create_person_video()
