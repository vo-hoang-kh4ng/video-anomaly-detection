# 🎯 Hướng Dẫn Sử Dụng Video Anomaly Detection System

## 📋 Yêu Cầu Hệ Thống

- Python 3.8+ (đã test với Python 3.12)
- Webcam (tùy chọn, cho real-time detection)
- GPU CUDA (tùy chọn, để tăng tốc độ xử lý)

## 🚀 Cài Đặt và Khởi Chạy

### Bước 1: Kích hoạt Virtual Environment
```bash
source ~/yolo_venv/bin/activate
```

### Bước 2: Di chuyển vào thư mục project
```bash
cd /home/kh4ng/YOLOv8
```

## 🎮 Các Cách Sử Dụng

### 1. 🌐 Chạy Web Dashboard (Khuyến nghị cho người mới)

```bash
python run_api.py
```

Sau đó mở trình duyệt và truy cập: http://localhost:8000

**Tính năng của Web Dashboard:**
- Upload và phân tích video
- Webcam real-time detection
- Xem kết quả trực quan
- Thống kê chi tiết
- Giao diện thân thiện

### 2. 🎬 Xử Lý Video File

#### Xử lý video cơ bản:
```bash
python run_video.py --input video.mp4 --display
```

#### Xử lý và lưu kết quả:
```bash
python run_video.py --input video.mp4 --output annotated_video.mp4 --save-results
```

#### Sử dụng model YOLOv8 lớn hơn (chính xác hơn):
```bash
python run_video.py --input video.mp4 --model yolov8s.pt --confidence 0.7 --display
```

### 3. 📹 Webcam Real-time Detection

#### Webcam mặc định:
```bash
python run_video.py --input webcam --display
```

#### Webcam cụ thể (nếu có nhiều camera):
```bash
python run_video.py --input 1 --display  # Camera index 1
```

### 4. 📁 Xử Lý Hàng Loạt Video

Để xử lý nhiều video trong một thư mục:
```bash
# Tạo script xử lý hàng loạt
for video in videos/*.mp4; do
    python run_video.py --input "$video" --output "results/$(basename "$video")" --save-results
done
```

## 🔧 Tùy Chỉnh Cấu Hình

### Các Model YOLOv8 Có Sẵn:
- `yolov8n.pt` - Nhanh nhất, ít chính xác nhất
- `yolov8s.pt` - Cân bằng tốc độ và độ chính xác
- `yolov8m.pt` - Chính xác hơn, chậm hơn
- `yolov8l.pt` - Rất chính xác, chậm
- `yolov8x.pt` - Chính xác nhất, chậm nhất

### Điều Chỉnh Ngưỡng Confidence:
- `0.3` - Phát hiện nhiều object hơn (có thể có false positive)
- `0.5` - Mặc định, cân bằng tốt
- `0.7` - Chỉ phát hiện object rất chắc chắn

## 🐛 Xử Lý Lỗi Thường Gặp

### 1. Lỗi "Could not open camera"
**Nguyên nhân:** Không có webcam hoặc webcam đang được sử dụng bởi ứng dụng khác

**Giải pháp:**
```bash
# Kiểm tra camera có sẵn
ls /dev/video*

# Thử camera index khác
python run_video.py --input 1 --display  # Thay 0 bằng 1, 2, etc.
```

### 2. Lỗi Import Module
**Nguyên nhân:** Chưa kích hoạt virtual environment

**Giải pháp:**
```bash
source ~/yolo_venv/bin/activate
cd /home/kh4ng/YOLOv8
```

### 3. Lỗi "Out of Memory"
**Nguyên nhân:** Video quá lớn hoặc model quá nặng

**Giải pháp:**
```bash
# Sử dụng model nhỏ hơn
python run_video.py --input video.mp4 --model yolov8n.pt

# Hoặc giảm resolution (cần chỉnh trong code)
```

### 4. Xử Lý Chậm
**Giải pháp:**
- Sử dụng model nhỏ hơn (`yolov8n.pt`)
- Tăng confidence threshold (`--confidence 0.7`)
- Sử dụng GPU nếu có

## 📊 Hiểu Kết Quả

### Các Loại Anomaly Được Phát Hiện:
1. **Trajectory Anomalies** - Đường đi bất thường
2. **Speed Anomalies** - Tốc độ bất thường
3. **Interaction Anomalies** - Tương tác bất thường
4. **Behavioral Anomalies** - Hành vi bất thường

### Mức Độ Nghiêm Trọng (Severity):
- `0.0 - 0.3`: Nhẹ (màu vàng)
- `0.3 - 0.7`: Trung bình (màu cam)
- `0.7 - 1.0`: Nghiêm trọng (màu đỏ)

## 🎯 Ví Dụ Sử Dụng Thực Tế

### 1. Giám Sát An Ninh Cửa Hàng:
```bash
python run_video.py --input webcam --display --confidence 0.6
```

### 2. Phân Tích Video Giao Thông:
```bash
python run_video.py --input traffic_video.mp4 --model yolov8s.pt --save-results
```

### 3. Kiểm Tra Video Sự Kiện:
```bash
python run_api.py  # Sử dụng web interface để upload video
```

## 📈 Tips Tối Ưu Hiệu Suất

1. **Cho Real-time Processing:**
   - Sử dụng `yolov8n.pt`
   - Tăng confidence threshold
   - Giảm resolution nếu cần

2. **Cho Độ Chính Xác Cao:**
   - Sử dụng `yolov8s.pt` hoặc lớn hơn
   - Giảm confidence threshold
   - Xử lý offline

3. **Tiết Kiệm Tài Nguyên:**
   - Đóng các ứng dụng khác
   - Sử dụng CPU-only version
   - Xử lý video nhỏ hơn

## 🆘 Hỗ Trợ

Nếu gặp vấn đề, hãy:
1. Kiểm tra lại virtual environment đã được kích hoạt
2. Đảm bảo tất cả dependencies đã được cài đặt
3. Kiểm tra log lỗi chi tiết
4. Thử với video/camera khác

## 🎉 Chúc Bạn Sử Dụng Thành Công!

Hệ thống này có thể phát hiện nhiều loại bất thường trong video như:
- Người di chuyển bất thường
- Tốc độ quá nhanh/chậm
- Tụ tập đông người
- Xâm nhập khu vực cấm
- Và nhiều hơn nữa!
