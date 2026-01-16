import os
import cv2
import torch  # 关键：CUDA/cuDNN优化

# ===================== 1. 环境变量+CUDA/cuDNN深度优化 =====================
# 解决OpenMP冲突（Windows必加）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 定位CUDA错误（强制同步，精准定位）
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
# 禁用cuDNN高危优化，解决非法指令
os.environ["CUDNN_DISABLE_REDUCTION_OP_OPTIMIZATION"] = "1"
os.environ["CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

# cuDNN确定性配置（避免随机算法导致的指令错误）
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False  # 关闭自动调优
torch.backends.cudnn.deterministic = True  # 强制确定性算法
torch.backends.cuda.matmul.allow_tf32 = False  # 禁用TF32，避免指令不兼容

from ultralytics import YOLO

# ===================== 2. 核心配置（适配RTX 4060 Laptop） =====================
DATASET_YAML_PATH = r"C:\Users\13396\Desktop\trash_class\data\data.yaml"
# 训练参数（极致轻量化，彻底解决CUDA错误）
EPOCHS = 50
BATCH_SIZE = 1  # 最低批次，显存占用降到最低
IMG_SIZE = 480  # 从640降为480，减少计算量（关键）
DEVICE = "0"  # 若仍报错，改为"cpu"（CPU训练，速度慢但稳定）
TEST_IMG_PATH = r"C:\Users\13396\Desktop\trash_class\test_img.jpg"
PROJECT_NAME = "yolov10_training_results"
MODEL_NAME = "trash_detection_model"

# ===================== 3. 检查文件 =====================
def check_files():
    if not os.path.exists(DATASET_YAML_PATH):
        raise FileNotFoundError(f"❌ 找不到data.yaml：{DATASET_YAML_PATH}")
    if TEST_IMG_PATH and not os.path.exists(TEST_IMG_PATH):
        print(f"⚠️  找不到测试图片：{TEST_IMG_PATH}，跳过预测")
        return False
    return True

# ===================== 4. YOLOv10训练主函数 =====================
def train_yolov10():
    test_img_exist = check_files()

    # 清空GPU缓存+限制显存使用率
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(0.7, device=0)  # 仅用70%显存
        print(f"✅ GPU显存已清空，使用率限制为70%")

    # 加载YOLOv10轻量版（yolov10n比yolov10s更适配低显存）
    model = YOLO("yolov10n.pt")  # 优先用nano版，s版可后续尝试

    # 开始训练（移除所有无效参数，仅保留核心+显存优化）
    print("\n🚀 开始训练YOLOv10模型（极致显存优化）...")
    train_results = model.train(
        data=DATASET_YAML_PATH,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        device=DEVICE,
        save=True,
        save_period=5,
        project=PROJECT_NAME,
        name=MODEL_NAME,
        pretrained=True,
        patience=10,
        augment=False,  # 关闭数据增强，减少GPU计算压力
        val=True,
        lr0=0.0005,  # 极低学习率，适配小批次
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,  # 延长热身，稳定训练初期
        cache=False,  # 关闭内存缓存，避免内存不足导致的波动
        workers=0,  # Windows强制单线程，避免多线程冲突
        amp=False,  # 关闭混合精度，彻底解决指令错误
    )

    # 验证模型
    print("\n📊 开始验证模型性能...")
    val_results = model.val()
    print(f"\n✅ 验证完成！mAP@50：{val_results.box.map50:.4f}")

    # 预测（可选）
    if test_img_exist:
        print("\n🔍 开始测试单张图片...")
        predict_results = model(TEST_IMG_PATH)
        result_img = predict_results[0].plot()
        save_img_path = "yolov10_prediction.jpg"
        cv2.imwrite(save_img_path, result_img)
        print(f"📸 预测结果已保存：{os.path.abspath(save_img_path)}")

    # 导出模型（异常捕获）
    print("\n📦 开始导出模型（ONNX格式）...")
    try:
        export_results = model.export(format="onnx")
        print(f"✅ 模型导出完成：{export_results}")
    except Exception as e:
        print(f"⚠️  模型导出失败：{str(e)}，已跳过")

    print(f"\n🎉 训练完成！结果保存在：{os.path.abspath(PROJECT_NAME)}/{MODEL_NAME}")

# ===================== 5. 运行训练 =====================
if __name__ == "__main__":
    train_yolov10()