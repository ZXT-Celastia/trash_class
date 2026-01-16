import os
# 解决OpenMP冲突（Windows必加）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO(r"C:\Users\13396\Desktop\trash_class\yolov8_training_results\trash_detection_model6\weights\best.pt")

# 导出为ONNX格式（此时onnx库已安装，可正常导出）
print("📦 开始导出模型为ONNX格式...")
export_results = model.export(format="onnx")
print(f"✅ 模型导出完成！导出路径：{export_results}")