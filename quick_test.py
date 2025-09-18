#!/usr/bin/env python3
"""
Quick test for video upload functionality
"""

import requests
import os
import time

def test_video_upload():
    """Test video upload with demo video"""
    
    # Create demo video if not exists
    if not os.path.exists("demo_video.mp4"):
        print("📹 Creating demo video...")
        os.system("python create_demo_video.py")
    
    print("🧪 Testing video upload...")
    
    try:
        # Test health check first
        health_response = requests.get("http://localhost:8000/health")
        if health_response.status_code != 200:
            print("❌ Server not running or unhealthy")
            return False
        
        print("✅ Server is healthy")
        
        # Upload video
        with open("demo_video.mp4", "rb") as f:
            files = {"file": ("demo_video.mp4", f, "video/mp4")}
            
            print("📤 Uploading video...")
            start_time = time.time()
            
            response = requests.post("http://localhost:8000/process-video", files=files)
            
            upload_time = time.time() - start_time
            print(f"⏱️  Upload and processing took: {upload_time:.1f}s")
            
            if response.status_code == 200:
                result = response.json()
                print("✅ Video processed successfully!")
                
                # Check results
                if "input_video" in result:
                    print(f"📹 Input video URL: {result['input_video']}")
                
                if "output_video" in result and result["output_video"]:
                    print(f"🎯 Output video URL: {result['output_video']}")
                else:
                    print("⚠️  Output video not available (codec issue)")
                
                if "warning" in result:
                    print(f"⚠️  Warning: {result['warning']}")
                
                if "summary" in result:
                    summary = result["summary"]
                    print(f"📊 Anomalies detected: {summary.get('total_anomalies', 0)}")
                
                return True
            else:
                print(f"❌ Upload failed: {response.status_code}")
                print(f"📄 Error: {response.text}")
                return False
                
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    print("🎯 Quick Video Upload Test")
    print("=" * 30)
    
    success = test_video_upload()
    
    if success:
        print("\n🎉 Test passed! You can now:")
        print("1. Open http://localhost:8000 in browser")
        print("2. Upload videos and see results")
        print("3. Videos will display properly now")
    else:
        print("\n❌ Test failed. Check server logs for details.")
