import cv2
from ultralytics import YOLO

# 1. 加载垃圾分类的YOLOv8模型
model = YOLO(r"C:\Users\13396\Desktop\trash_class\model\best10.pt")
print("模型支持的类别：", model.names)  # 确认类别

# 2. 输入图片路径
img_path = r"C:\Users\13396\Desktop\trash_class\新建文件夹"
frame = cv2.imread(img_path)

# 3. 图片增强（提高对比度）
frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=30)

# 4. 运行检测（降低置信度阈值）
results = model.predict(source=frame, conf=0.1)

# 5. 绘制检测框并显示
annotated_frame = results[0].plot()
cv2.imshow("垃圾分类检测", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()