#!/usr/bin/env python3
"""
Debug script to check video processing issues
"""

import cv2
import os
import sys
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from main import VideoAnomalyDetector

def debug_video_processing():
    """Debug video processing step by step"""
    
    print("🔍 Debugging Video Processing")
    print("=" * 40)
    
    # Check if demo video exists
    demo_video = "demo_video.mp4"
    if not os.path.exists(demo_video):
        print("📹 Creating demo video...")
        os.system("python create_demo_video.py")
    
    if not os.path.exists(demo_video):
        print("❌ Cannot create demo video")
        return False
    
    print(f"✅ Demo video exists: {demo_video}")
    
    # Check video properties
    cap = cv2.VideoCapture(demo_video)
    if not cap.isOpened():
        print("❌ Cannot open demo video")
        return False
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📊 Video properties:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    
    cap.release()
    
    # Test different codecs manually
    print("\n🎬 Testing video codecs...")
    
    test_output = "test_output.mp4"
    codecs_to_test = [
        ('mp4v', '.mp4'),
        ('XVID', '.avi'),
        ('MJPG', '.avi'),
        ('avc1', '.mp4'),
        ('H264', '.mp4')
    ]
    
    working_codec = None
    
    for codec_name, ext in codecs_to_test:
        test_file = f"test_{codec_name.lower()}{ext}"
        try:
            print(f"   Testing {codec_name}...")
            
            # Open input video
            cap = cv2.VideoCapture(demo_video)
            
            # Create writer
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            writer = cv2.VideoWriter(test_file, fourcc, fps, (width, height))
            
            if not writer.isOpened():
                print(f"   ❌ {codec_name}: Cannot create writer")
                cap.release()
                continue
            
            # Write a few test frames
            frames_written = 0
            for i in range(min(30, total_frames)):  # Test with first 30 frames
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add simple annotation for testing
                cv2.putText(frame, f"Frame {i}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                writer.write(frame)
                frames_written += 1
            
            cap.release()
            writer.release()
            
            # Check if file was created and has content
            if os.path.exists(test_file):
                file_size = os.path.getsize(test_file)
                print(f"   ✅ {codec_name}: Created {test_file} ({file_size} bytes, {frames_written} frames)")
                
                if file_size > 1000:  # File has reasonable size
                    working_codec = (codec_name, ext)
                    
                    # Test if video can be read back
                    test_cap = cv2.VideoCapture(test_file)
                    if test_cap.isOpened():
                        test_frames = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        print(f"   ✅ {codec_name}: Video readable, {test_frames} frames")
                        test_cap.release()
                        break
                    else:
                        print(f"   ⚠️  {codec_name}: Video not readable")
                        test_cap.release()
                else:
                    print(f"   ⚠️  {codec_name}: File too small")
            else:
                print(f"   ❌ {codec_name}: File not created")
                
        except Exception as e:
            print(f"   ❌ {codec_name}: Error - {e}")
            
        # Clean up test file
        if os.path.exists(test_file):
            try:
                os.remove(test_file)
            except:
                pass
    
    if working_codec:
        print(f"\n🎉 Best working codec: {working_codec[0]} with {working_codec[1]}")
        
        # Test full processing with working codec
        print("\n🔄 Testing full video processing...")
        
        try:
            detector = VideoAnomalyDetector()
            
            output_file = f"debug_output{working_codec[1]}"
            results = detector.process_video(
                video_path=demo_video,
                output_video=output_file,
                save_results=False,
                display=False
            )
            
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                print(f"✅ Full processing successful: {output_file} ({file_size} bytes)")
                
                # Test video playback
                test_cap = cv2.VideoCapture(output_file)
                if test_cap.isOpened():
                    test_frames = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    print(f"✅ Output video readable: {test_frames} frames")
                    test_cap.release()
                    
                    # Clean up
                    os.remove(output_file)
                    return True
                else:
                    print("❌ Output video not readable")
                    test_cap.release()
            else:
                print("❌ Output video not created")
                
        except Exception as e:
            print(f"❌ Full processing failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\n❌ No working codec found")
    
    return False

if __name__ == "__main__":
    success = debug_video_processing()
    if success:
        print("\n🎉 Video processing is working correctly")
    else:
        print("\n❌ Video processing has issues")
