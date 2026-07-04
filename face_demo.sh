#!/bin/sh
# K230 人脸识别演示 - 启动脚本
# 放在SD卡根目录，K230启动后执行:
#   cd /sdcard && sh face_demo.sh

echo "========================================="
echo "  K230 Smart Face Recognition Demo"
echo "  Model: MobileFaceNet + RetinaFace"
echo "========================================="

# 设置工作目录
cd /sdcard

# 检查文件
if [ ! -f "face_recognition.elf" ]; then
    echo "[ERROR] face_recognition.elf not found!"
    exit 1
fi
if [ ! -f "face_detect_640.kmodel" ]; then
    echo "[ERROR] face_detect_640.kmodel not found!"
    exit 1
fi
if [ ! -f "face_recognize.kmodel" ]; then
    echo "[ERROR] face_recognize.kmodel not found!"
    exit 1
fi

# 创建人脸数据库目录
mkdir -p face_db

echo "[CONFIG]"
echo "  Detection model:  face_detect_640.kmodel"
echo "  Recognition model: face_recognize.kmodel"
echo "  Database dir:      face_db/"
echo "  Detection thresh:  0.6"
echo "  NMS thresh:        0.2"
echo "  Max faces:         100"
echo "  Recog thresh:      75"
echo ""
echo "[CONTROLS]"
echo "  按 'i' 键注册当前检测到的最大人脸"
echo "  按 'r' 键重置人脸数据库"
echo "  按 ESC 退出程序"
echo ""
echo "[INFO] 启动摄像头识别..."
echo "========================================="

# 运行人脸识别程序
# 参数: kmodel_det det_thres nms_thres kmodel_recg max_reg recg_thres input_mode debug_mode db_dir
./face_recognition.elf face_detect_640.kmodel 0.6 0.2 face_recognize.kmodel 100 75 None 0 face_db

echo "[INFO] Demo finished."
