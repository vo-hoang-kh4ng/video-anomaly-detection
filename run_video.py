#!/usr/bin/env python3
"""
Script to run video anomaly detection
"""

import sys
import os
import argparse
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

# Import the main module
from main import VideoAnomalyDetector

def main():
    parser = argparse.ArgumentParser(description='Video Anomaly Detection System')
    parser.add_argument('--input', type=str, required=True,
                        help='Input source: video file path, "webcam", or camera index')
    parser.add_argument('--output', type=str, 
                        help='Output video path (optional)')
    parser.add_argument('--display', action='store_true',
                        help='Display results in real-time')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='YOLOv8 model path')
    parser.add_argument('--confidence', type=float, default=0.5,
                        help='Detection confidence threshold')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')
    
    args = parser.parse_args()
    
    print("🎯 Initializing Video Anomaly Detection System...")
    
    # Initialize detector
    detector = VideoAnomalyDetector(
        yolo_model=args.model,
        confidence_threshold=args.confidence
    )
    
    try:
        if args.input.lower() == 'webcam' or args.input.isdigit():
            print("📹 Starting webcam detection...")
            camera_id = 0 if args.input.lower() == 'webcam' else int(args.input)
            detector.process_webcam(camera_id=camera_id, display=args.display)
        else:
            print(f"🎬 Processing video: {args.input}")
            results = detector.process_video(
                video_path=args.input,
                output_video=args.output,
                display=args.display,
                save_results=args.save_results
            )
            
            if results:
                print(f"\n📊 Processing completed!")
                print(f"   Total frames: {results.get('total_frames', 0)}")
                print(f"   Anomaly frames: {results.get('summary', {}).get('anomaly_frames', 0)}")
                print(f"   Max severity: {results.get('summary', {}).get('max_severity', 0):.2f}")
                
    except KeyboardInterrupt:
        print("\n👋 Processing stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
