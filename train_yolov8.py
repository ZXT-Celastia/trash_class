import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO
import cv2

# ===================== 1. 核心配置（根据你的数据集修改这部分） =====================
# 数据集配置文件路径（data.yaml），优先用绝对路径避免报错
DATASET_YAML_PATH = r"C:\Users\13396\Desktop\trash_class\data\data.yaml"  # 替换为你的data.yaml路径
# 训练参数
EPOCHS = 50  # 训练轮数：新手可先设30，数据量大可设100+
BATCH_SIZE = 4  # CPU训练改2/1，有显卡再改4/8（显存不足会报错）
IMG_SIZE = 640  # 输入图片尺寸：YOLO默认640，也可设416/800
DEVICE = "0"  # 无NVIDIA显卡用cpu，有显卡改"0"
# 测试图片路径（可选，改为单张图片路径，如test/images/xxx.jpg，暂时注释掉避免报错）
# TEST_IMG_PATH = r"C:\Users\13396\Desktop\trash_class\data\test\images\test_trash.jpg"
TEST_IMG_PATH = ""  # 先置空，后续替换为具体图片路径
# 模型保存路径
PROJECT_NAME = "yolov8_training_results"  # 训练结果根目录
MODEL_NAME = "trash_detection_model"  # 模型文件夹名

# ===================== 2. 检查必要文件是否存在 =====================
def check_files():
    """检查数据集配置文件和测试图片是否存在"""
    # 检查data.yaml
    if not os.path.exists(DATASET_YAML_PATH):
        raise FileNotFoundError(f"❌ 找不到data.yaml文件！路径：{DATASET_YAML_PATH}\n请确认路径是否正确或数据集是否解压完整")
    # 检查测试图片（可选，不存在则跳过测试）
    if TEST_IMG_PATH and not os.path.exists(TEST_IMG_PATH):
        print(f"⚠️  找不到测试图片：{TEST_IMG_PATH}，训练后将跳过单张图片测试")
        return False
    return True

# ===================== 3. 模型训练主函数 =====================
def train_yolov8():
    # 前置检查
    test_img_exist = check_files()

    # 加载YOLOv8预训练模型（可选模型：yolov8n.pt(轻量)、yolov8s.pt(小)、yolov8m.pt(中)）
    model = YOLO("yolov8n.pt")  # 加载预训练权重

    # 开始训练
    print("\n🚀 开始训练YOLOv8模型...")
    train_results = model.train(
        data=DATASET_YAML_PATH,  # 数据集配置文件路径
        epochs=EPOCHS,  # 训练轮数
        batch=BATCH_SIZE,  # 批次大小
        imgsz=IMG_SIZE,  # 输入图片尺寸
        device=DEVICE,  # 训练设备
        save=True,  # 保存训练好的模型
        save_period=5,  # 每5轮保存一次检查点（可选）
        project=PROJECT_NAME,  # 训练结果保存到的根目录
        name=MODEL_NAME,  # 模型文件夹名
        pretrained=True,  # 使用预训练权重
        patience=10,  # 早停：10轮无精度提升则停止训练
        lr0=0.01,  # 初始学习率（默认即可）
        augment=True,  # 开启数据增强
        val=True  # 训练时同步验证
    )

    # 训练完成后，验证模型性能
    print("\n📊 开始验证模型性能...")
    val_results = model.val()  # 验证集评估
    # 打印核心指标：mAP@50（目标检测核心指标）
    print(f"\n✅ 验证完成！模型mAP@50：{val_results.box.map50:.4f}")

    # 单张图片预测（可选，解除注释后需替换为具体图片路径）
    # if test_img_exist:
    #     print("\n🔍 开始测试单张图片...")
    #     predict_results = model(TEST_IMG_PATH)  # 预测图片
    #     # 保存预测结果图片
    #     result_img = predict_results[0].plot()  # 绘制检测框
    #     save_img_path = "yolov8_prediction.jpg"
    #     cv2.imwrite(save_img_path, result_img)
    #     print(f"📸 预测结果已保存：{os.path.abspath(save_img_path)}")

    # 模型导出（可选，支持ONNX、TensorRT等格式）
    print("\n📦 开始导出模型（ONNX格式）...")
    export_results = model.export(format="onnx")  # 导出为ONNX格式
    print(f"✅ 模型导出完成：{export_results}")

    # 打印训练结果路径
    print(f"\n🎉 训练全流程完成！训练结果保存在：{os.path.abspath(PROJECT_NAME)}/{MODEL_NAME}")

# ===================== 4. 运行训练 =====================
if __name__ == "__main__":
    train_yolov8()