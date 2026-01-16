import os
import cv2
import torch  # 用于GPU/cuDNN优化

# 解决OpenMP库冲突（Windows必加）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# CUDA调试：定位具体错误
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
# 新增：cuDNN优化，解决执行失败错误
os.environ["CUDNN_DISABLE_REDUCTION_OP_OPTIMIZATION"] = "1"
os.environ["CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION"] = "1"
# 配置cuDNN使用确定性算法，关闭自动调优
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

from ultralytics import YOLO

# ===================== 1. 核心配置（适配Ultralytics参数） =====================
DATASET_YAML_PATH = r"C:\Users\13396\Desktop\trash_class\data\data.yaml"
# 训练参数（针对RTX 4060 Laptop + cuDNN错误优化）
EPOCHS = 50  # 训练轮数
BATCH_SIZE = 1  # 彻底降低批次，解决cuDNN执行失败
IMG_SIZE = 640  # 若仍报错，改为480（IMG_SIZE = 480）
DEVICE = "0"  # GPU设备（CPU设为"cpu"）
TEST_IMG_PATH = r"C:\Users\13396\Desktop\trash_class\test_img.jpg"  # 可选
PROJECT_NAME = "yolov9_training_results"
MODEL_NAME = "trash_detection_model"

# ===================== 2. 检查必要文件 =====================
def check_files():
    """检查数据集配置文件和测试图片是否存在"""
    if not os.path.exists(DATASET_YAML_PATH):
        raise FileNotFoundError(f"❌ 找不到data.yaml：{DATASET_YAML_PATH}")
    if TEST_IMG_PATH and not os.path.exists(TEST_IMG_PATH):
        print(f"⚠️  找不到测试图片：{TEST_IMG_PATH}，跳过预测")
        return False
    return True

# ===================== 4. 模型训练主函数（移除无效参数） =====================
def train_yolov9():
    test_img_exist = check_files()

    # GPU显存优化（关键，解决CUDA错误）
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # 清空GPU缓存
        torch.cuda.set_per_process_memory_fraction(0.8, device=0)  # 限制GPU使用率80%
        print(f"✅ GPU显存已清空，使用率限制为80%")

    # 加载YOLOv9模型（轻量版优先）
    model = YOLO("yolov9t.pt")  # yolov9t.pt（tiny）/yolov9c.pt（基础）

    # 开始训练（移除无效参数，优化cuDNN）
    print("\n🚀 开始训练YOLOv9模型（已适配Ultralytics参数+cuDNN优化）...")
    train_results = model.train(
        data=DATASET_YAML_PATH,  # 数据集配置文件
        epochs=EPOCHS,           # 训练轮数
        batch=BATCH_SIZE,        # 批次大小（已降到1）
        imgsz=IMG_SIZE,          # 输入图片尺寸
        device=DEVICE,           # 训练设备
        save=True,               # 保存模型
        save_period=5,           # 每5轮保存检查点
        project=PROJECT_NAME,    # 结果保存根目录
        name=MODEL_NAME,         # 模型文件夹名
        pretrained=True,         # 使用预训练权重
        patience=10,             # 早停（10轮无提升则停止）
        augment=True,            # 开启数据增强（若数据少，可设为False）
        val=True,                # 训练时验证
        lr0=0.001,               # 初始学习率（降低以适配小批次）
        lrf=0.01,                # 最终学习率
        weight_decay=0.0005,     # 权重衰减
        warmup_epochs=3,         # 热身轮数
        # 保留有效显存优化参数，关闭内存缓存
        cache=False,             # 关闭ram缓存，解决内存不足问题
        workers=0,               # Windows设为0，避免多线程冲突
        amp=False,               # 关闭自动混合精度训练（解决CUDA指令错误）
    )

    # 验证模型性能
    print("\n📊 开始验证模型性能...")
    val_results = model.val()
    print(f"\n✅ 验证完成！mAP@50：{val_results.box.map50:.4f}")

    # 单张图片预测（可选）
    if test_img_exist:
        print("\n🔍 开始测试单张图片...")
        predict_results = model(TEST_IMG_PATH)
        result_img = predict_results[0].plot()
        save_img_path = "yolov9_prediction.jpg"
        cv2.imwrite(save_img_path, result_img)
        print(f"📸 预测结果已保存：{os.path.abspath(save_img_path)}")

    # 模型导出（异常捕获）
    print("\n📦 开始导出模型（ONNX格式）...")
    try:
        export_results = model.export(format="onnx")
        print(f"✅ 模型导出完成：{export_results}")
    except Exception as e:
        print(f"⚠️  模型导出失败：{str(e)}，已跳过导出步骤")

    print(f"\n🎉 训练完成！结果保存在：{os.path.abspath(PROJECT_NAME)}/{MODEL_NAME}")

# ===================== 5. 运行训练 =====================
if __name__ == "__main__":
    train_yolov9()