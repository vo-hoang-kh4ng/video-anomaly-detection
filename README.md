# Video Anomaly Detection System

A comprehensive system for detecting abnormal behavior in livestream videos using YOLOv8 object detection and advanced trajectory analysis with ComplexVAD algorithms.

## 🎯 Features

- **🔍 Real-time Object Detection**: Uses YOLOv8 for accurate person and object detection
- **🎯 Multi-Object Tracking**: Implements ByteTrack for robust object tracking across frames
- **🕸️ Scene Graph Analysis**: Generates temporal scene graphs for interaction analysis
- **⚠️ Anomaly Detection**: Detects unusual behaviors based on trajectory patterns and interactions
- **📊 Web Dashboard**: Interactive dashboard for video monitoring and anomaly visualization
- **📚 Dataset Support**: Compatible with UCSD Ped2, Avenue, ShanghaiTech, and ComplexVAD datasets
- **🚀 REST API**: FastAPI backend for easy integration
- **📈 Comprehensive Evaluation**: Built-in metrics and evaluation tools

## 🚀 Quick Start

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/video-anomaly-detection.git
cd video-anomaly-detection
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Test the system**
```bash
python test_system.py
```

### Basic Usage

#### 1. Process a Video File
```bash
python src/main.py --input your_video.mp4 --output annotated_video.mp4 --display
```

#### 2. Real-time Webcam Detection
```bash
python src/main.py --input webcam --display
```

#### 3. Start Web Dashboard
```bash
python src/api/main.py
```
Then open http://localhost:8000 in your browser.

## 📁 Project Structure

```
video-anomaly-detection/
├── src/
│   ├── detection/          # YOLOv8 detection modules
│   │   ├── __init__.py
│   │   └── yolo_detector.py
│   ├── tracking/           # Object tracking algorithms
│   │   ├── __init__.py
│   │   └── byte_tracker.py
│   ├── scene_graph/        # Scene graph generation
│   │   ├── __init__.py
│   │   └── scene_analyzer.py
│   ├── anomaly/            # Anomaly detection algorithms
│   │   ├── __init__.py
│   │   └── anomaly_detector.py
│   ├── api/                # FastAPI backend
│   │   ├── __init__.py
│   │   └── main.py
│   ├── datasets/           # Dataset loaders
│   │   ├── __init__.py
│   │   └── dataset_loader.py
│   ├── evaluation/         # Evaluation metrics
│   │   ├── __init__.py
│   │   └── metrics.py
│   ├── utils/              # Utilities
│   │   ├── __init__.py
│   │   └── config.py
│   └── main.py             # Main processing pipeline
├── config/
│   └── config.yaml         # Configuration file
├── data/                   # Dataset storage
├── output/                 # Output directory
├── requirements.txt        # Dependencies
├── setup.py               # Package setup
├── test_system.py         # Comprehensive test suite
└── README.md              # This file
```

## 🔧 Configuration

The system uses a YAML configuration file (`config/config.yaml`) for easy customization:

```yaml
# Model Configuration
model:
  yolo_model: "yolov8n.pt"
  confidence_threshold: 0.5

# Anomaly Detection
anomaly_detection:
  trajectory_window: 30
  anomaly_threshold: 0.5
  
# API Settings
api:
  host: "0.0.0.0"
  port: 8000
```

## 📊 Supported Datasets

### 1. UCSD Pedestrian Dataset (Ped2)
```bash
# Download and extract to data/UCSD_Ped2/
python src/main.py --dataset ucsd_ped2 --data-path data/UCSD_Ped2/
```

### 2. CUHK Avenue Dataset
```bash
# Download and extract to data/Avenue/
python src/main.py --dataset avenue --data-path data/Avenue/
```

### 3. ShanghaiTech Campus Dataset
```bash
# Download and extract to data/ShanghaiTech/
python src/main.py --dataset shanghaitech --data-path data/ShanghaiTech/
```

### 4. ComplexVAD Dataset (when available)
```bash
# Download and extract to data/ComplexVAD/
python src/main.py --dataset complexvad --data-path data/ComplexVAD/
```

## 🎮 Usage Examples

### Command Line Interface

#### Basic Video Processing
```bash
# Process single video
python src/main.py --input video.mp4

# Process with custom settings
python src/main.py --input video.mp4 --model yolov8s.pt --confidence 0.7

# Save annotated video
python src/main.py --input video.mp4 --output annotated.mp4

# Process directory of videos
python src/main.py --input videos/ --output-dir results/
```

#### Real-time Processing
```bash
# Webcam with display
python src/main.py --input webcam --display

# IP camera
python src/main.py --input rtsp://camera_ip:port/stream --display
```

### Web API

#### Start the Server
```bash
python src/api/main.py
```

#### API Endpoints
- `GET /` - Web dashboard
- `POST /process-video` - Upload and process video
- `POST /process-frame` - Process single frame
- `POST /start-webcam` - Start webcam processing
- `GET /status` - Get processing status
- `GET /health` - Health check

#### Example API Usage
```python
import requests

# Process video file
with open('video.mp4', 'rb') as f:
    response = requests.post('http://localhost:8000/process-video', 
                           files={'file': f})
    results = response.json()

# Get status
status = requests.get('http://localhost:8000/status').json()
print(f"Frames processed: {status['frames_processed']}")
```

### Python API

```python
from src.main import VideoAnomalyDetector

# Initialize detector
detector = VideoAnomalyDetector(
    yolo_model="yolov8n.pt",
    confidence_threshold=0.5
)

# Process video
results = detector.process_video("video.mp4")

# Process single frame
import cv2
frame = cv2.imread("frame.jpg")
frame_result = detector.process_frame(frame, 0)

print(f"Detected {len(frame_result['anomalies'])} anomalies")
```

## 🧪 Testing and Evaluation

### Run Comprehensive Tests
```bash
python test_system.py
```

### Evaluate on Dataset
```python
from src.datasets.dataset_loader import DatasetFactory
from src.evaluation.metrics import AnomalyMetrics
from src.main import VideoAnomalyDetector

# Load dataset
dataset = DatasetFactory.create_dataset('ucsd_ped2', 'data/UCSD_Ped2')

# Initialize detector and evaluator
detector = VideoAnomalyDetector()
metrics = AnomalyMetrics()

# Evaluate
for video_id in dataset.get_video_list():
    for frame_id, frame in enumerate(dataset.get_video_frames(video_id)):
        result = detector.process_frame(frame, frame_id)
        
        # Extract anomaly score
        max_severity = max([a['severity'] for a in result['anomalies']], default=0.0)
        
        # Add to metrics
        gt_labels = dataset.get_ground_truth(video_id)
        if frame_id < len(gt_labels):
            metrics.add_video_results([max_severity], [gt_labels[frame_id]])

# Generate evaluation report
metrics.generate_report("evaluation_results", "UCSD Ped2")
```

## 🔍 Anomaly Types Detected

The system can detect various types of anomalies:

1. **Trajectory Anomalies**
   - Erratic movement patterns
   - Unusual paths
   - Zigzag motion

2. **Speed Anomalies**
   - Unusually fast movement
   - Sudden stops
   - Speed variations

3. **Interaction Anomalies**
   - Collision risks
   - Crowding/gathering
   - Object interactions

4. **Behavioral Anomalies**
   - Loitering
   - Boundary violations
   - Restricted area access

## ⚙️ Advanced Configuration

### Custom Anomaly Detection Rules
```python
# Modify anomaly thresholds
detector.anomaly_detector.anomaly_threshold = 0.3
detector.scene_analyzer.collision_threshold = 30.0

# Add custom restricted zones
restricted_zones = [
    {'bbox': [100, 100, 200, 200], 'name': 'restricted_area'}
]
```

### Performance Optimization
```python
# Use GPU acceleration
detector = VideoAnomalyDetector(
    yolo_model="yolov8n.pt",
    device="cuda"  # or "cpu"
)

# Adjust processing resolution
config.set('video.max_resolution', [1280, 720])
```

## 📈 Performance Metrics

The system provides comprehensive evaluation metrics:

- **Frame-level metrics**: Accuracy, Precision, Recall, F1-Score
- **Video-level metrics**: Video-level anomaly detection performance
- **ROC/PR curves**: Visual performance analysis
- **Confusion matrices**: Detailed classification results

## 🐛 Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**
```bash
# Install CUDA-compatible PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. **Memory Issues**
```bash
# Reduce batch size or resolution
python src/main.py --input video.mp4 --max-resolution 640 480
```

3. **Slow Processing**
```bash
# Use smaller YOLOv8 model
python src/main.py --input video.mp4 --model yolov8n.pt
```

### Debug Mode
```bash
# Enable verbose logging
python src/main.py --input video.mp4 --verbose
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **YOLOv8**: Ultralytics for the excellent object detection framework
- **ByteTrack**: For the robust multi-object tracking algorithm
- **FastAPI**: For the modern web framework
- **OpenCV**: For computer vision utilities
- **Research Community**: For the public anomaly detection datasets

## 📞 Support

- 📧 Email: your.email@example.com
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/video-anomaly-detection/issues)
- 📖 Documentation: [Wiki](https://github.com/yourusername/video-anomaly-detection/wiki)

---

**Made with ❤️ for the computer vision community**
