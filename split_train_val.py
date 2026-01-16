import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP冲突
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"    # 可选：定位CUDA错误
os.environ["TORCH_USE_CUDA_DSA"] = "1"      # 可选：显示详细CUDA错误

from ultralytics import YOLO
import cv2

# ===================== 1. 核心配置 =====================
DATASET_YAML_PATH = r"C:\Users\13396\Desktop\trash_class\data\data.yaml"
EPOCHS = 50
BATCH_SIZE = 4
IMG_SIZE = 640
DEVICE = "0"
TEST_IMG_PATH = ""
PROJECT_NAME = "yolov8_training_results"
MODEL_NAME = "trash_detection_model"

# ===================== 2. 检查文件 =====================
def check_files():
    if not os.path.exists(DATASET_YAML_PATH):
        raise FileNotFoundError(f"❌ 找不到data.yaml：{DATASET_YAML_PATH}")
    if TEST_IMG_PATH and not os.path.exists(TEST_IMG_PATH):
        print(f"⚠️  找不到测试图片：{TEST_IMG_PATH}，跳过预测")
        return False
    return True

# ===================== 3. 训练主函数 =====================
def train_yolov8():
    test_img_exist = check_files()

    # 加载YOLOv8模型（注意：这里不需要改，resume是train的参数，不是模型加载的参数）
    model = YOLO("yolov8n.pt")  # 加载预训练模型，断点会在train时自动加载

    # 开始训练：resume=True 放在这里的参数列表中
    print("\n🚀 开始训练YOLOv8模型（从断点恢复）...")
    train_results = model.train(
        data=DATASET_YAML_PATH,  # 数据集配置
        epochs=EPOCHS,           # 总训练轮数
        batch=BATCH_SIZE,        # 批次大小
        imgsz=IMG_SIZE,          # 输入图片尺寸
        device=DEVICE,           # GPU设备
        resume=True,             # 关键：加载最后一个断点继续训练（位置在这里！）
        save=True,               # 保存模型
        save_period=5,           # 每5轮保存检查点
        project=PROJECT_NAME,    # 结果保存根目录
        name=MODEL_NAME,         # 模型文件夹名
        pretrained=True,         # 使用预训练权重（断点训练时不影响）
        patience=10,             # 早停轮数
        augment=True,            # 数据增强
        val=True,                # 训练时验证
        lr0=0.01,                # 初始学习率
        # 可选：添加显存优化参数
        cache="ram",             # 缓存数据集到内存，减少显存波动
        workers=2,               # 降低数据加载线程数，减少CPU-GPU冲突
        pin_memory=False,        # 关闭内存引脚，减少显存占用
    )

    # 后续的验证、预测、导出逻辑（不变）
    print("\n📊 开始验证模型性能...")
    val_results = model.val()
    print(f"\n✅ 验证完成！mAP@50：{val_results.box.map50:.4f}")

    if test_img_exist:
        print("\n🔍 开始测试单张图片...")
        predict_results = model(TEST_IMG_PATH)
        result_img = predict_results[0].plot()
        cv2.imwrite("yolov8_prediction.jpg", result_img)
        print(f"📸 预测结果已保存：{os.path.abspath('yolov8_prediction.jpg')}")

    print("\n📦 开始导出模型（ONNX格式）...")
    export_results = model.export(format="onnx")
    print(f"✅ 模型导出完成：{export_results}")

    print(f"\n🎉 训练完成！结果保存在：{os.path.abspath(PROJECT_NAME)}/{MODEL_NAME}")

# ===================== 4. 运行训练 =====================
if __name__ == "__main__":
    train_yolov8()