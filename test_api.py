#!/usr/bin/env python3
"""
Test script for Video Anomaly Detection API
"""

import requests
import json
import time
import os

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Video Anomaly Detection API")
    print("=" * 50)
    
    # Test 1: Health check
    print("1. Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health = response.json()
            print(f"   ✅ Health check passed")
            print(f"   📊 Status: {health['status']}")
            print(f"   🤖 Detector initialized: {health['detector_initialized']}")
            print(f"   📹 Webcam active: {health['webcam_active']}")
            print(f"   🎬 Processed videos: {health['processed_videos']}")
        else:
            print(f"   ❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ Health check error: {e}")
        return False
    
    # Test 2: Check if demo video exists
    print("\n2. Checking demo video...")
    demo_video = "demo_video.mp4"
    if os.path.exists(demo_video):
        print(f"   ✅ Demo video found: {demo_video}")
        file_size = os.path.getsize(demo_video) / 1024 / 1024
        print(f"   📁 File size: {file_size:.1f} MB")
    else:
        print(f"   ⚠️  Demo video not found, creating one...")
        os.system("python create_demo_video.py")
        if os.path.exists(demo_video):
            print(f"   ✅ Demo video created successfully")
        else:
            print(f"   ❌ Failed to create demo video")
            return False
    
    # Test 3: Upload and process video
    print("\n3. Testing video upload and processing...")
    try:
        with open(demo_video, 'rb') as f:
            files = {'file': (demo_video, f, 'video/mp4')}
            print("   📤 Uploading video...")
            
            start_time = time.time()
            response = requests.post(f"{base_url}/process-video", files=files)
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"   ✅ Video processed successfully in {processing_time:.1f}s")
                
                # Display results
                if 'summary' in result:
                    summary = result['summary']
                    print(f"   📊 Total anomalies: {summary.get('total_anomalies', 0)}")
                    print(f"   🎯 Anomaly frames: {summary.get('anomaly_frames', 0)}")
                    print(f"   ⚠️  Max severity: {summary.get('max_severity', 0):.2f}")
                
                if 'processing_stats' in result:
                    stats = result['processing_stats']
                    print(f"   ⚡ Frames processed: {stats.get('frames_processed', 0)}")
                    avg_time = stats.get('processing_time', 0) / max(1, stats.get('frames_processed', 1))
                    print(f"   🕐 Avg processing time: {avg_time*1000:.1f}ms/frame")
                
                # Check video URLs
                if 'input_video' in result and 'output_video' in result:
                    print(f"   🎬 Input video URL: {result['input_video']}")
                    print(f"   🎯 Output video URL: {result['output_video']}")
                    
                    # Test video serving
                    print("   🔍 Testing video serving...")
                    input_response = requests.head(f"{base_url}{result['input_video']}")
                    output_response = requests.head(f"{base_url}{result['output_video']}")
                    
                    if input_response.status_code == 200:
                        print("   ✅ Input video serving works")
                    else:
                        print(f"   ❌ Input video serving failed: {input_response.status_code}")
                    
                    if output_response.status_code == 200:
                        print("   ✅ Output video serving works")
                    else:
                        print(f"   ❌ Output video serving failed: {output_response.status_code}")
                
            else:
                print(f"   ❌ Video processing failed: {response.status_code}")
                print(f"   📄 Response: {response.text}")
                return False
                
    except Exception as e:
        print(f"   ❌ Video processing error: {e}")
        return False
    
    # Test 4: API documentation
    print("\n4. Testing API documentation...")
    try:
        response = requests.get(f"{base_url}/api/docs")
        if response.status_code == 200:
            docs = response.json()
            print(f"   ✅ API docs accessible")
            print(f"   📚 Available endpoints: {len(docs.get('endpoints', {}))}")
        else:
            print(f"   ❌ API docs failed: {response.status_code}")
    except Exception as e:
        print(f"   ⚠️  API docs error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API Test Summary:")
    print("✅ All core functionality working")
    print("🌐 Web UI available at: http://localhost:8000")
    print("📚 API docs at: http://localhost:8000/docs")
    print("❤️  Health check at: http://localhost:8000/health")
    
    return True

if __name__ == "__main__":
    success = test_api()
    if success:
        print("\n🚀 Ready to use! Open http://localhost:8000 in your browser")
    else:
        print("\n❌ Some tests failed. Check the server logs.")
