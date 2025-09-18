"""
FastAPI Server for Video Anomaly Detection
Provides REST API endpoints for real-time anomaly detection
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import json
import io
import base64
from typing import List, Dict, Optional
import asyncio
import uuid
from pathlib import Path
import tempfile
import os

# Import our detection modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

# Import from parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))
from main import VideoAnomalyDetector


app = FastAPI(
    title="Video Anomaly Detection API",
    description="Real-time anomaly detection in video streams using YOLOv8 and ComplexVAD",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detector instance
detector = None
processing_jobs = {}  # Store background processing jobs


@app.on_event("startup")
async def startup_event():
    """Initialize the detector on startup"""
    global detector
    detector = VideoAnomalyDetector()
    print("Video Anomaly Detector initialized")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main dashboard"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Video Anomaly Detection Dashboard</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; }
            .header { background: #2c3e50; color: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }
            .card { background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .upload-area { border: 2px dashed #3498db; padding: 40px; text-align: center; border-radius: 8px; }
            .button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
            .button:hover { background: #2980b9; }
            .results { margin-top: 20px; }
            .anomaly-item { background: #e74c3c; color: white; padding: 10px; margin: 5px 0; border-radius: 4px; }
            .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; }
            .stat-card { background: #34495e; color: white; padding: 20px; border-radius: 8px; text-align: center; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎥 Video Anomaly Detection System</h1>
                <p>Upload videos or use webcam for real-time anomaly detection using YOLOv8 + ComplexVAD</p>
            </div>
            
            <div class="card">
                <h2>Upload Video</h2>
                <div class="upload-area" id="uploadArea">
                    <input type="file" id="videoFile" accept="video/*" style="display: none;" onchange="handleFileSelect(event)">
                    <button class="button" onclick="document.getElementById('videoFile').click()">
                        📁 Select Video File
                    </button>
                    <p>Or drag and drop a video file here</p>
                    <div id="videoPreview" style="margin-top: 20px; display: none;">
                        <video id="previewVideo" controls style="max-width: 100%; max-height: 300px;">
                            Your browser does not support the video tag.
                        </video>
                        <p id="videoInfo"></p>
                    </div>
                </div>
                <button class="button" onclick="processVideo()" style="margin-top: 10px;" id="analyzeBtn" disabled>
                    🔍 Analyze Video
                </button>
                <div id="processingStatus" style="margin-top: 10px; display: none;">
                    <div style="background: #3498db; height: 4px; border-radius: 2px; overflow: hidden;">
                        <div id="progressBar" style="background: #2ecc71; height: 100%; width: 0%; transition: width 0.3s;"></div>
                    </div>
                    <p id="processingText">Processing...</p>
                </div>
            </div>
            
            <div class="card">
                <h2>Webcam Detection</h2>
                <button class="button" onclick="startWebcam()">📹 Start Webcam Detection</button>
                <button class="button" onclick="stopWebcam()" style="background: #e74c3c;">⏹️ Stop</button>
            </div>
            
            <div class="card">
                <h2>Live Results</h2>
                <div id="results" class="results">
                    <p>No analysis running...</p>
                </div>
            </div>
            
            <div class="card">
                <h2>Statistics</h2>
                <div id="stats" class="stats">
                    <div class="stat-card">
                        <h3>Frames Processed</h3>
                        <div id="framesProcessed">0</div>
                    </div>
                    <div class="stat-card">
                        <h3>Anomalies Detected</h3>
                        <div id="anomaliesDetected">0</div>
                    </div>
                    <div class="stat-card">
                        <h3>Active Tracks</h3>
                        <div id="activeTracks">0</div>
                    </div>
                    <div class="stat-card">
                        <h3>Processing Speed</h3>
                        <div id="processingSpeed">0 ms/frame</div>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            let processingInterval;
            let selectedFile = null;
            
            // Handle file selection
            function handleFileSelect(event) {
                const file = event.target.files[0];
                if (file) {
                    selectedFile = file;
                    displayVideoPreview(file);
                    document.getElementById('analyzeBtn').disabled = false;
                }
            }
            
            // Display video preview
            function displayVideoPreview(file) {
                const videoPreview = document.getElementById('videoPreview');
                const previewVideo = document.getElementById('previewVideo');
                const videoInfo = document.getElementById('videoInfo');
                
                // Create object URL for video preview
                const videoURL = URL.createObjectURL(file);
                previewVideo.src = videoURL;
                
                // Show preview
                videoPreview.style.display = 'block';
                
                // Display file info
                const fileSize = (file.size / 1024 / 1024).toFixed(2);
                videoInfo.innerHTML = `
                    <strong>File:</strong> ${file.name}<br>
                    <strong>Size:</strong> ${fileSize} MB<br>
                    <strong>Type:</strong> ${file.type}
                `;
                
                // Clean up URL when video loads
                previewVideo.onloadeddata = function() {
                    const duration = Math.round(previewVideo.duration);
                    const minutes = Math.floor(duration / 60);
                    const seconds = duration % 60;
                    videoInfo.innerHTML += `<br><strong>Duration:</strong> ${minutes}:${seconds.toString().padStart(2, '0')}`;
                };
            }
            
            // Add drag and drop functionality
            const uploadArea = document.getElementById('uploadArea');
            
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.style.backgroundColor = '#ecf0f1';
            });
            
            uploadArea.addEventListener('dragleave', (e) => {
                e.preventDefault();
                uploadArea.style.backgroundColor = '';
            });
            
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.style.backgroundColor = '';
                
                const files = e.dataTransfer.files;
                if (files.length > 0 && files[0].type.startsWith('video/')) {
                    document.getElementById('videoFile').files = files;
                    handleFileSelect({ target: { files: files } });
                } else {
                    alert('Please drop a valid video file');
                }
            });
            
            async function processVideo() {
                if (!selectedFile) {
                    alert('Please select a video file first');
                    return;
                }
                
                const formData = new FormData();
                formData.append('file', selectedFile);
                
                // Show processing status
                document.getElementById('processingStatus').style.display = 'block';
                document.getElementById('analyzeBtn').disabled = true;
                document.getElementById('processingText').textContent = 'Uploading and processing video...';
                
                // Simulate progress (since we don't have real progress from backend)
                let progress = 0;
                const progressInterval = setInterval(() => {
                    progress += Math.random() * 10;
                    if (progress > 90) progress = 90;
                    document.getElementById('progressBar').style.width = progress + '%';
                }, 500);
                
                try {
                    const response = await fetch('/process-video', {
                        method: 'POST',
                        body: formData
                    });
                    
                    clearInterval(progressInterval);
                    document.getElementById('progressBar').style.width = '100%';
                    
                    if (response.ok) {
                        const result = await response.json();
                        displayResults(result);
                        document.getElementById('processingText').textContent = 'Processing completed!';
                    } else {
                        throw new Error(`Server error: ${response.status}`);
                    }
                } catch (error) {
                    clearInterval(progressInterval);
                    document.getElementById('results').innerHTML = '<p style="color: red;">Error processing video: ' + error.message + '</p>';
                    document.getElementById('processingText').textContent = 'Processing failed!';
                } finally {
                    document.getElementById('analyzeBtn').disabled = false;
                    setTimeout(() => {
                        document.getElementById('processingStatus').style.display = 'none';
                    }, 3000);
                }
            }
            
            function displayResults(results) {
                const resultsDiv = document.getElementById('results');
                let html = '<h3>🎉 Analysis Complete</h3>';
                
                // Video comparison section
                if (results.input_video) {
                    // Add timestamp to prevent caching
                    const timestamp = new Date().getTime();
                    const inputVideoUrl = `${results.input_video}?t=${timestamp}`;
                    const outputVideoUrl = results.output_video ? `${results.output_video}?t=${timestamp}` : null;
                    
                    if (results.output_video) {
                        // Both videos available
                        html += `
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;">
                                <div>
                                    <h4>📹 Original Video</h4>
                                    <video controls preload="metadata" style="width: 100%; max-height: 300px;" key="input-${timestamp}">
                                        <source src="${inputVideoUrl}" type="video/mp4">
                                        Your browser does not support the video tag.
                                    </video>
                                </div>
                                <div>
                                    <h4>🎯 Processed Video (with Anomaly Detection)</h4>
                                    <video controls preload="metadata" style="width: 100%; max-height: 300px;" key="output-${timestamp}">
                                        <source src="${outputVideoUrl}" type="video/mp4">
                                        Your browser does not support the video tag.
                                    </video>
                                    <p style="font-size: 12px; color: #666; margin-top: 5px;">
                                        If video appears black, try refreshing the page or right-click → Reload
                                    </p>
                                </div>
                            </div>
                        `;
                    } else {
                        // Only input video available
                        html += `
                            <div style="margin: 20px 0;">
                                <h4>📹 Original Video</h4>
                                <video controls preload="metadata" style="width: 100%; max-width: 600px; max-height: 400px;">
                                    <source src="${inputVideoUrl}" type="video/mp4">
                                    Your browser does not support the video tag.
                                </video>
                                ${results.warning ? `<p style="color: orange; margin-top: 10px;">⚠️ ${results.warning}</p>` : ''}
                            </div>
                        `;
                    }
                }
                
                // Statistics
                if (results.summary) {
                    html += `
                        <div style="background: #f8f9fa; padding: 15px; border-radius: 8px; margin: 20px 0;">
                            <h4>📊 Analysis Summary</h4>
                            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                                <div><strong>Total Anomalies:</strong> ${results.summary.total_anomalies}</div>
                                <div><strong>Anomaly Frames:</strong> ${results.summary.anomaly_frames}</div>
                                <div><strong>Max Severity:</strong> ${results.summary.max_severity.toFixed(2)}</div>
                                <div><strong>Avg Objects/Frame:</strong> ${results.summary.avg_objects_per_frame.toFixed(1)}</div>
                            </div>
                        </div>
                    `;
                }
                
                // Processing stats
                if (results.processing_stats) {
                    const stats = results.processing_stats;
                    const avgTime = stats.processing_time / Math.max(1, stats.frames_processed);
                    html += `
                        <div style="background: #e8f5e8; padding: 15px; border-radius: 8px; margin: 20px 0;">
                            <h4>⚡ Processing Statistics</h4>
                            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                                <div><strong>Frames Processed:</strong> ${stats.frames_processed}</div>
                                <div><strong>Total Detections:</strong> ${stats.total_detections}</div>
                                <div><strong>Avg Processing Time:</strong> ${(avgTime * 1000).toFixed(1)}ms/frame</div>
                                <div><strong>Total Processing Time:</strong> ${stats.processing_time.toFixed(1)}s</div>
                            </div>
                        </div>
                    `;
                }
                
                // Recent anomalies
                if (results.frames && results.frames.length > 0) {
                    const anomalousFrames = results.frames.filter(f => f.anomalies && f.anomalies.length > 0).slice(-10);
                    
                    if (anomalousFrames.length > 0) {
                        html += '<h4>🚨 Recent Anomalies Detected:</h4>';
                        anomalousFrames.forEach(frame => {
                            frame.anomalies.forEach(anomaly => {
                                const severityColor = anomaly.severity > 0.7 ? '#e74c3c' : 
                                                    anomaly.severity > 0.3 ? '#f39c12' : '#f1c40f';
                                html += `<div class="anomaly-item" style="background: ${severityColor};">
                                    <strong>Frame ${frame.frame_id}:</strong> ${anomaly.type} 
                                    <span style="float: right;">Severity: ${anomaly.severity.toFixed(2)}</span>
                                    <br><small>${anomaly.description}</small>
                                </div>`;
                            });
                        });
                    }
                }
                
                // Download links
                if (results.output_video) {
                    html += `
                        <div style="margin-top: 20px; text-align: center;">
                            <a href="${results.output_video}" download="processed_video.mp4" class="button">
                                💾 Download Processed Video
                            </a>
                        </div>
                    `;
                }
                
                resultsDiv.innerHTML = html;
            }
            
            async function startWebcam() {
                try {
                    const response = await fetch('/start-webcam', { method: 'POST' });
                    const result = await response.json();
                    
                    if (result.status === 'started') {
                        document.getElementById('results').innerHTML = '<p>Webcam detection started...</p>';
                        startPolling();
                    }
                } catch (error) {
                    alert('Error starting webcam: ' + error.message);
                }
            }
            
            async function stopWebcam() {
                try {
                    await fetch('/stop-webcam', { method: 'POST' });
                    stopPolling();
                    document.getElementById('results').innerHTML = '<p>Webcam detection stopped.</p>';
                } catch (error) {
                    console.error('Error stopping webcam:', error);
                }
            }
            
            function startPolling() {
                processingInterval = setInterval(async () => {
                    try {
                        const response = await fetch('/status');
                        const status = await response.json();
                        updateStats(status);
                    } catch (error) {
                        console.error('Error fetching status:', error);
                    }
                }, 1000);
            }
            
            function stopPolling() {
                if (processingInterval) {
                    clearInterval(processingInterval);
                }
            }
            
            function updateStats(status) {
                document.getElementById('framesProcessed').textContent = status.frames_processed || 0;
                document.getElementById('anomaliesDetected').textContent = status.total_anomalies || 0;
                document.getElementById('activeTracks').textContent = status.active_tracks || 0;
                document.getElementById('processingSpeed').textContent = 
                    (status.avg_processing_time ? (status.avg_processing_time * 1000).toFixed(1) : 0) + ' ms/frame';
                
                if (status.recent_anomalies && status.recent_anomalies.length > 0) {
                    let html = '<h3>Recent Anomalies:</h3>';
                    status.recent_anomalies.slice(-5).forEach(anomaly => {
                        html += `<div class="anomaly-item">
                            ${anomaly.type} (Severity: ${anomaly.severity.toFixed(2)})
                            <br><small>${anomaly.description}</small>
                        </div>`;
                    });
                    document.getElementById('results').innerHTML = html;
                }
            }
        </script>
    </body>
    </html>
    """


@app.post("/process-video")
async def process_video(file: UploadFile = File(...)):
    """Process uploaded video file"""
    if not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a video")
    
    # Create unique filename
    file_id = str(uuid.uuid4())
    input_path = f"/tmp/input_{file_id}.mp4"
    output_path = f"/tmp/output_{file_id}.mp4"
    
    try:
        # Save uploaded file
        content = await file.read()
        with open(input_path, 'wb') as f:
            f.write(content)
        
        print(f"Processing uploaded video: {file.filename} ({len(content)} bytes)")
        
        # Process video with output
        results = detector.process_video(
            video_path=input_path,
            output_video=output_path,
            save_results=False,
            display=False
        )
        
        # Check if output video was created
        output_exists = os.path.exists(output_path)
        print(f"Output video created: {output_exists}")
        
        # Add file paths to results
        results['input_video'] = f"/video/input/{file_id}"
        if output_exists:
            results['output_video'] = f"/video/output/{file_id}"
        else:
            results['output_video'] = None
            results['warning'] = "Output video could not be created due to codec issues"
        
        results['file_id'] = file_id
        
        # Store file paths for serving
        processing_jobs[file_id] = {
            'input_path': input_path,
            'output_path': output_path if output_exists else None,
            'results': results,
            'timestamp': asyncio.get_event_loop().time()
        }
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            """Recursively convert numpy types to native Python types"""
            if isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            elif hasattr(obj, 'tolist'):  # numpy array
                return obj.tolist()
            else:
                return obj
        
        # Convert all numpy types in results
        results = convert_numpy_types(results)
        
        print(f"Video processing completed successfully for {file_id}")
        return JSONResponse(content=results)
    
    except Exception as e:
        print(f"Error processing video: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Clean up on error
        for path in [input_path, output_path]:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except:
                    pass
        
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")


@app.post("/process-frame")
async def process_frame(file: UploadFile = File(...)):
    """Process single frame/image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Process frame
        frame_result = detector.process_frame(frame, 0)
        
        # Visualize results
        vis_frame = detector.visualize_results(frame, frame_result)
        
        # Encode result image
        _, buffer = cv2.imencode('.jpg', vis_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "results": frame_result,
            "annotated_image": f"data:image/jpeg;base64,{img_base64}"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Global webcam state
webcam_active = False
webcam_stats = {
    'frames_processed': 0,
    'total_anomalies': 0,
    'active_tracks': 0,
    'avg_processing_time': 0.0,
    'recent_anomalies': []
}


@app.post("/start-webcam")
async def start_webcam():
    """Start webcam processing"""
    global webcam_active
    
    if webcam_active:
        return {"status": "already_running"}
    
    webcam_active = True
    
    # Start webcam processing in background
    asyncio.create_task(webcam_processing_task())
    
    return {"status": "started"}


@app.post("/stop-webcam")
async def stop_webcam():
    """Stop webcam processing"""
    global webcam_active
    webcam_active = False
    return {"status": "stopped"}


@app.get("/status")
async def get_status():
    """Get current processing status"""
    return webcam_stats


async def webcam_processing_task():
    """Background task for webcam processing"""
    global webcam_active, webcam_stats
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        webcam_active = False
        return
    
    frame_id = 0
    
    try:
        while webcam_active:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            frame_result = detector.process_frame(frame, frame_id)
            
            # Update stats
            webcam_stats['frames_processed'] = frame_id + 1
            webcam_stats['active_tracks'] = len(frame_result['tracked_objects'])
            webcam_stats['avg_processing_time'] = frame_result['processing_time']
            
            # Add anomalies to recent list
            for anomaly in frame_result['anomalies']:
                webcam_stats['recent_anomalies'].append(anomaly)
                webcam_stats['total_anomalies'] += 1
            
            # Keep only recent anomalies
            webcam_stats['recent_anomalies'] = webcam_stats['recent_anomalies'][-20:]
            
            frame_id += 1
            
            # Small delay to prevent overwhelming
            await asyncio.sleep(0.1)
    
    finally:
        cap.release()
        webcam_active = False


@app.get("/video/input/{file_id}")
async def serve_input_video(file_id: str):
    """Serve input video file"""
    if file_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Video not found")
    
    input_path = processing_jobs[file_id]['input_path']
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Video file not found")
    
    return FileResponse(
        input_path,
        media_type="video/mp4",
        filename=f"input_{file_id}.mp4"
    )


@app.get("/video/output/{file_id}")
async def serve_output_video(file_id: str):
    """Serve processed output video file"""
    if file_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Video not found")
    
    output_path = processing_jobs[file_id]['output_path']
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Processed video not found")
    
    # Check file size
    file_size = os.path.getsize(output_path)
    print(f"Serving output video: {output_path} ({file_size} bytes)")
    
    if file_size < 1000:
        raise HTTPException(status_code=404, detail="Processed video file is corrupted")
    
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=f"output_{file_id}.mp4",
        headers={"Accept-Ranges": "bytes"}
    )


@app.get("/debug/videos")
async def debug_videos():
    """Debug endpoint to check video files"""
    debug_info = {}
    
    for file_id, job in processing_jobs.items():
        input_path = job.get('input_path')
        output_path = job.get('output_path')
        
        debug_info[file_id] = {
            'input_exists': os.path.exists(input_path) if input_path else False,
            'input_size': os.path.getsize(input_path) if input_path and os.path.exists(input_path) else 0,
            'output_exists': os.path.exists(output_path) if output_path else False,
            'output_size': os.path.getsize(output_path) if output_path and os.path.exists(output_path) else 0,
            'input_path': input_path,
            'output_path': output_path
        }
    
    return debug_info


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "detector_initialized": detector is not None,
        "webcam_active": webcam_active,
        "processed_videos": len(processing_jobs)
    }


@app.get("/api/docs")
async def get_api_docs():
    """Get API documentation"""
    return {
        "endpoints": {
            "/": "Main dashboard (HTML)",
            "/process-video": "POST - Upload and process video file",
            "/process-frame": "POST - Process single image frame",
            "/start-webcam": "POST - Start webcam processing",
            "/stop-webcam": "POST - Stop webcam processing",
            "/status": "GET - Get current processing status",
            "/health": "GET - Health check"
        },
        "features": [
            "Real-time object detection using YOLOv8",
            "Multi-object tracking with ByteTrack",
            "Scene graph generation and analysis",
            "Anomaly detection with ComplexVAD",
            "Web dashboard for visualization",
            "REST API for integration"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    
    print("Starting Video Anomaly Detection API Server...")
    print("Dashboard will be available at: http://localhost:8000")
    print("API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
