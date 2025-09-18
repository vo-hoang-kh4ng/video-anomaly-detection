#!/bin/bash

# Video Anomaly Detection System - Quick Start Script
# Tác giả: Video Anomaly Detection Team

echo "🎯 Video Anomaly Detection System - Quick Start"
echo "================================================"

# Kiểm tra virtual environment
if [ ! -d "$HOME/yolo_venv" ]; then
    echo "❌ Virtual environment không tồn tại!"
    echo "Vui lòng chạy lại quá trình cài đặt."
    exit 1
fi

# Kích hoạt virtual environment
source ~/yolo_venv/bin/activate

# Kiểm tra thư mục hiện tại
if [ ! -f "run_api.py" ]; then
    echo "❌ Vui lòng chạy script này từ thư mục YOLOv8!"
    echo "cd /home/kh4ng/YOLOv8"
    exit 1
fi

echo ""
echo "Chọn chế độ chạy:"
echo "1. 🌐 Web Dashboard (Khuyến nghị)"
echo "2. 🎬 Xử lý video file"
echo "3. 📹 Webcam real-time"
echo "4. 🧪 Tạo video demo"
echo "5. 📚 Xem hướng dẫn"
echo ""

read -p "Nhập lựa chọn (1-5): " choice

case $choice in
    1)
        echo "🚀 Khởi động Web Dashboard..."
        echo "Truy cập: http://localhost:8000"
        echo "Nhấn Ctrl+C để dừng"
        python run_api.py
        ;;
    2)
        echo ""
        read -p "📁 Nhập đường dẫn video file: " video_path
        if [ ! -f "$video_path" ]; then
            echo "❌ File không tồn tại: $video_path"
            exit 1
        fi
        
        echo "🎬 Đang xử lý video..."
        python run_video.py --input "$video_path" --display --save-results
        ;;
    3)
        echo "📹 Khởi động webcam detection..."
        echo "Nhấn 'q' để thoát"
        python run_video.py --input webcam --display
        ;;
    4)
        echo "🧪 Tạo video demo..."
        python create_demo_video.py
        echo "✅ Video demo đã được tạo: demo_video.mp4"
        echo ""
        read -p "Có muốn xử lý video demo không? (y/n): " process_demo
        if [ "$process_demo" = "y" ] || [ "$process_demo" = "Y" ]; then
            python run_video.py --input demo_video.mp4 --display --save-results
        fi
        ;;
    5)
        echo "📚 Mở hướng dẫn sử dụng..."
        if command -v less &> /dev/null; then
            less HUONG_DAN_SU_DUNG.md
        else
            cat HUONG_DAN_SU_DUNG.md
        fi
        ;;
    *)
        echo "❌ Lựa chọn không hợp lệ!"
        exit 1
        ;;
esac

echo ""
echo "👋 Cảm ơn bạn đã sử dụng Video Anomaly Detection System!"
