# 🎯 Video Anomaly Detection System

Hệ thống phát hiện bất thường trong video sử dụng YOLOv8 và thuật toán ComplexVAD.

## 🚀 Khởi Chạy Nhanh

```bash
# 1. Kích hoạt virtual environment
source ~/yolo_venv/bin/activate

# 2. Di chuyển vào thư mục project
cd /home/kh4ng/YOLOv8

# 3. Chạy script khởi động
./start.sh
```

## 🎮 Các Chế Độ Sử Dụng

### 1. 🌐 Web Dashboard (Dễ nhất)
```bash
python run_api.py
```
Truy cập: http://localhost:8000

### 2. 🎬 Xử Lý Video
```bash
python run_video.py --input video.mp4 --display --save-results
```

### 3. 📹 Webcam Real-time
```bash
python run_video.py --input webcam --display
```

### 4. 🧪 Tạo Video Demo
```bash
python create_demo_video.py
```

## 📊 Tính Năng

- ✅ Phát hiện đối tượng real-time với YOLOv8
- ✅ Theo dõi đa đối tượng với ByteTrack
- ✅ Phân tích scene graph
- ✅ Phát hiện bất thường với ComplexVAD
- ✅ Web dashboard trực quan
- ✅ REST API đầy đủ
- ✅ Hỗ trợ nhiều dataset

## 🔧 Yêu Cầu Hệ Thống

- Python 3.8+ (đã test với 3.12)
- Virtual environment: `~/yolo_venv`
- Webcam (tùy chọn)
- GPU CUDA (tùy chọn)

## 📚 Tài Liệu

- **Hướng dẫn chi tiết**: `HUONG_DAN_SU_DUNG.md`
- **API Documentation**: http://localhost:8000/docs (khi chạy server)
- **Health Check**: http://localhost:8000/health

## 🐛 Xử Lý Lỗi

### Lỗi webcam:
```bash
# Kiểm tra camera
ls /dev/video*

# Thử camera khác
python run_video.py --input 1 --display
```

### Lỗi import:
```bash
# Kích hoạt lại virtual environment
source ~/yolo_venv/bin/activate
```

### Xử lý chậm:
```bash
# Sử dụng model nhỏ hơn
python run_video.py --input video.mp4 --model yolov8n.pt
```

## 🎯 Ví Dụ Sử Dụng

```bash
# Xử lý video với model lớn
python run_video.py --input video.mp4 --model yolov8s.pt --confidence 0.7 --display

# Webcam với confidence cao
python run_video.py --input webcam --confidence 0.8 --display

# Chỉ lưu kết quả, không hiển thị
python run_video.py --input video.mp4 --save-results
```

## 📞 Hỗ Trợ

- 📖 Xem `HUONG_DAN_SU_DUNG.md` để biết chi tiết
- 🚀 Chạy `./start.sh` để sử dụng menu tương tác
- 🌐 Sử dụng Web Dashboard cho trải nghiệm tốt nhất

---

**🎉 Chúc bạn sử dụng thành công!**
