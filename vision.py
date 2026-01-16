import os
import json
import cv2
import torch
from datetime import datetime
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QTextBrowser, QFileDialog,
                               QSlider, QDoubleSpinBox, QApplication)
from PySide6.QtCore import (Qt, QTimer, QDir, Slot)
from PySide6.QtGui import QIcon, QPixmap, QImage
from ultralytics import YOLO


class MyWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # 初始化变量
        self.model = None
        self.timer = QTimer()  # 图片/视频检测定时器
        self.timer1 = QTimer()  # 视频帧刷新定时器
        self.cap = None  # 视频捕获对象
        self.video = None  # 视频路径
        self.file_path = None  # 选中的文件路径
        self.base_name = None  # 模型名称
        self.value = 0.5  # 置信度阈值
        self.oriVideoLabel = None  # 原始视频/图片显示标签
        self.detectlabel = None  # 检测结果显示标签
        self.outputField = None  # 日志输出框
        self.selectModel = None  # 模型选择下拉框
        self.start_detect = None  # 开始检测按钮
        self.stopDetectBtn = None  # 停止检测按钮
        self.openImageBtn = None  # 文件上传按钮
        self.confidence_slider = None  # 置信度滑块组件

        # 初始化界面
        self.init_gui()
        # 绑定定时器信号
        self.timer1.timeout.connect(self.video_show)

    def init_gui(self):
        """初始化界面（修复重复定义+完整布局）"""
        # 基础窗口设置
        self.folder_path = r"C:\Users\13396\Desktop\trash_class\model"  # 模型文件夹路径
        self.setFixedSize(1300, 650)
        self.setWindowTitle('目标检测')
        # 确保图标文件存在，避免报错
        icon_path = "logo.jpg" if os.path.exists("logo.jpg") else ""
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

        # 中心组件+主布局
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # ---------------------- 1. 视频/图片显示区域 ----------------------
        top_layout = QHBoxLayout()
        # 原始视频/图片标签
        self.oriVideoLabel = QLabel(self)
        self.oriVideoLabel.setFixedSize(530, 400)
        self.oriVideoLabel.setStyleSheet('border: 2px solid #ccc; border-radius: 10px; margin-top:75px;')
        self.oriVideoLabel.setAlignment(Qt.AlignCenter)
        self.oriVideoLabel.setText("原始画面")

        # 检测结果标签
        self.detectlabel = QLabel(self)
        self.detectlabel.setFixedSize(530, 400)
        self.detectlabel.setStyleSheet('border: 2px solid #ccc; border-radius: 10px; margin-top:75px;')
        self.detectlabel.setAlignment(Qt.AlignCenter)
        self.detectlabel.setText("检测结果")

        top_layout.addWidget(self.oriVideoLabel)
        top_layout.addWidget(self.detectlabel)
        main_layout.addLayout(top_layout)

        # ---------------------- 2. 功能按钮+模型选择区域 ----------------------
        func_layout = QHBoxLayout()

        # 模型选择下拉框 + 加载按钮
        select_model_layout = QVBoxLayout()
        self.selectModel = QLabel("模型列表") if not self.selectModel else self.selectModel
        # 修复：改为QComboBox（下拉框）
        from PySide6.QtWidgets import QComboBox
        self.selectModel = QComboBox()
        self.selectModel.setFixedSize(100, 30)
        # 遍历模型文件夹加载.pt文件
        if os.path.exists(self.folder_path):
            for filename in os.listdir(self.folder_path):
                if filename.endswith('.pt'):
                    self.selectModel.addItem(os.path.splitext(filename)[0])

        # 加载模型按钮
        self.loadModel = QPushButton('🔄️加载模型')
        self.loadModel.setFixedSize(100, 50)
        self.loadModel.setStyleSheet("""
            QPushButton {  
                background-color: white; 
                border: 2px solid gray;  
                border-radius: 10px;  
                padding: 5px;
                font-size: 14px; 
            }  
            QPushButton:hover {  
                background-color: #f0f0f0;  
            }  
        """)
        self.loadModel.clicked.connect(self.load_model)

        select_model_layout.addWidget(self.selectModel)
        select_model_layout.addWidget(self.loadModel)
        func_layout.addLayout(select_model_layout)

        # 置信度阈值滑块
        self.init_confidence_slider()
        func_layout.addWidget(self.confidence_slider)

        # 文件上传按钮
        self.openImageBtn = QPushButton('🖼️文件上传')
        self.openImageBtn.setFixedSize(100, 65)
        self.openImageBtn.setStyleSheet("""
            QPushButton {  
                background-color: white; 
                border: 2px solid gray;  
                border-radius: 10px;  
                padding: 5px;
                font-size: 14px; 
                margin-bottom: 15px;
            }  
            QPushButton:hover {  
                background-color: #f0f0f0;  
            }  
        """)
        self.openImageBtn.clicked.connect(self.upload_file)
        self.openImageBtn.setEnabled(False)
        func_layout.addWidget(self.openImageBtn)

        # 开始检测按钮
        self.start_detect = QPushButton('🔍开始检测')
        self.start_detect.setFixedSize(100, 50)
        self.start_detect.setStyleSheet("""
            QPushButton {  
                background-color: white; 
                border: 2px solid gray;  
                border-radius: 10px;  
                padding: 5px;
                font-size: 14px;
            }  
            QPushButton:hover {  
                background-color: #f0f0f0;  
            }  
        """)
        self.start_detect.clicked.connect(self.show_detect)
        self.start_detect.setEnabled(False)
        func_layout.addWidget(self.start_detect)

        # 停止检测按钮
        self.stopDetectBtn = QPushButton('🛑停止')
        self.stopDetectBtn.setFixedSize(100, 50)
        self.stopDetectBtn.setEnabled(False)
        self.stopDetectBtn.clicked.connect(self.stop_detect)
        func_layout.addWidget(self.stopDetectBtn)

        main_layout.addLayout(func_layout)

        # ---------------------- 3. 日志输出区域 ----------------------
        self.outputField = QTextBrowser()
        self.outputField.setFixedSize(1280, 180)
        self.outputField.setStyleSheet('border: 2px solid #ccc; border-radius: 10px; padding: 5px;')
        main_layout.addWidget(self.outputField)

    def init_confidence_slider(self):
        """初始化置信度滑块组件"""
        self.confidence_slider = QWidget()
        layout = QVBoxLayout()
        hlayout = QHBoxLayout()
        self.confidence_slider.setFixedSize(250, 64)

        # 标签
        self.con_label = QLabel('置信度阈值', self)
        self.con_label.setStyleSheet('font-size: 14px; font-family: "Microsoft YaHei";')

        # 滑块
        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.setMinimum(1)
        self.slider.setMaximum(99)
        self.slider.setValue(50)
        self.slider.setTickInterval(10)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.setFixedSize(170, 30)

        # 数值显示框
        self.spinbox = QDoubleSpinBox(self)
        self.spinbox.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.spinbox.setMinimum(0.01)
        self.spinbox.setMaximum(0.99)
        self.spinbox.setSingleStep(0.01)
        self.spinbox.setValue(0.5)
        self.spinbox.setDecimals(2)
        self.spinbox.setFixedSize(60, 30)
        self.spinbox.setStyleSheet('border: 2px solid gray; border-radius: 10px; '
                                   'padding: 5px; background-color: #f0f0f0; font-size: 14px;')

        # 布局拼接
        layout.addWidget(self.con_label)
        hlayout.addWidget(self.slider)
        hlayout.addWidget(self.spinbox)
        layout.addLayout(hlayout)
        self.confidence_slider.setLayout(layout)
        self.confidence_slider.setEnabled(False)

        # 绑定信号
        self.slider.valueChanged.connect(self.updateSpinBox)
        self.spinbox.valueChanged.connect(self.updateSlider)

    @Slot(int)
    def updateSpinBox(self, value):
        """滑块同步到数值框"""
        self.value = value / 100.0
        self.spinbox.setValue(self.value)

    @Slot(float)
    def updateSlider(self, value):
        """数值框同步到滑块"""
        self.value = value
        self.slider.setValue(int(value * 100))

    def load_model(self):
        """加载YOLO模型"""
        if self.selectModel.count() == 0:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 模型文件夹无.pt文件！')
            return

        filename = self.selectModel.currentText()
        full_path = os.path.join(self.folder_path, filename + '.pt')

        if not os.path.exists(full_path):
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 模型文件不存在：{full_path}')
            return

        self.base_name = os.path.splitext(os.path.basename(full_path))[0]
        try:
            # 加载YOLO模型
            self.model = YOLO(full_path)
            # 启用功能按钮
            self.start_detect.setEnabled(True)
            self.stopDetectBtn.setEnabled(True)
            self.openImageBtn.setEnabled(True)
            self.confidence_slider.setEnabled(True)
            # 日志输出
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 模型加载成功: {filename}')
            self.outputField.append(
                f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 请选择置信度阈值（当前：{self.value}）')
        except Exception as e:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 模型加载失败：{str(e)}')

    def upload_file(self):
        """上传图片/视频文件"""
        self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 请选择检测文件')
        # 打开文件对话框
        file_dialog = QFileDialog()
        file_dialog.setDirectory(QDir(r"C:\Users\13396\Desktop\trash_class\data\valid") if os.path.exists("./valid_file") else QDir.currentPath())
        file_path, _ = file_dialog.getOpenFileName(self, "选择检测文件", "",
                                                   '图片文件 (*.jpg *.png);;视频文件 (*.mp4 *.avi)')

        if not file_path:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 未选择任何文件')
            return

        self.file_path = file_path
        self.outputField.append(
            f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 选中文件：{os.path.basename(file_path)}')

        # 显示原始文件（图片/视频第一帧）
        if file_path.endswith(('.jpg', '.png')):
            self.show_original_image(file_path)
        elif file_path.endswith(('.mp4', '.avi')):
            self.show_original_video_frame(file_path)

    def show_original_image(self, img_path):
        """显示原始图片"""
        img = cv2.imread(img_path)
        if img is None:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 图片加载失败')
            return
        # 转换为QPixmap显示
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.oriVideoLabel.size(), Qt.KeepAspectRatio,
                                                  Qt.SmoothTransformation)
        self.oriVideoLabel.setPixmap(pixmap)

    def show_original_video_frame(self, video_path):
        """显示视频第一帧"""
        self.cap = cv2.VideoCapture(video_path)
        ret, frame = self.cap.read()
        if ret:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_img).scaled(self.oriVideoLabel.size(), Qt.KeepAspectRatio,
                                                      Qt.SmoothTransformation)
            self.oriVideoLabel.setPixmap(pixmap)
        else:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 视频加载失败')

    def show_detect(self):
        """执行检测（图片/视频）"""
        if self.model is None:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 请先加载模型！')
            return
        if self.file_path is None:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 请先选择检测文件！')
            return

        self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 开始检测（置信度：{self.value}）')

        # 图片检测
        if self.file_path.endswith(('.jpg', '.png')):
            self.detect_image()
        # 视频检测
        elif self.file_path.endswith(('.mp4', '.avi')):
            self.cap = cv2.VideoCapture(self.file_path)
            self.timer1.start(30)  # 30ms刷新一帧（约30fps）

    def detect_image(self):
        """检测单张图片"""
        img = cv2.imread(self.file_path)
        if img is None:
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 图片加载失败')
            return

        # YOLO检测
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results = self.model(img, imgsz=[448, 352], device=device, conf=self.value)

        # 绘制检测结果
        detect_img = results[0].plot()
        # 转换为QPixmap显示
        img_rgb = cv2.cvtColor(detect_img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.detectlabel.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.detectlabel.setPixmap(pixmap)

        # 输出检测结果
        self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 图片检测完成！')
        for box in results[0].boxes:
            cls_name = self.model.names[int(box.cls)]
            conf = box.conf.item()
            self.outputField.append(f'  - 检测到：{cls_name}（置信度：{conf:.2f}）')

    def video_show(self):
        """视频帧检测+显示"""
        if self.cap is None or not self.cap.isOpened():
            self.timer1.stop()
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 视频播放完成/异常')
            return

        ret, frame = self.cap.read()
        if not ret:
            self.timer1.stop()
            self.cap.release()
            self.cap = None
            self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 视频检测完成！')
            return

        # YOLO检测
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        results = self.model(frame, imgsz=[448, 352], device=device, conf=self.value)
        detect_frame = results[0].plot()

        # 显示原始帧
        ori_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h1, w1, ch1 = ori_rgb.shape
        bytes1 = ch1 * w1
        qt_ori = QImage(ori_rgb.data, w1, h1, bytes1, QImage.Format_RGB888)
        pix_ori = QPixmap.fromImage(qt_ori).scaled(self.oriVideoLabel.size(), Qt.KeepAspectRatio,
                                                   Qt.SmoothTransformation)
        self.oriVideoLabel.setPixmap(pix_ori)

        # 显示检测帧
        det_rgb = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2RGB)
        h2, w2, ch2 = det_rgb.shape
        bytes2 = ch2 * w2
        qt_det = QImage(det_rgb.data, w2, h2, bytes2, QImage.Format_RGB888)
        pix_det = QPixmap.fromImage(qt_det).scaled(self.detectlabel.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.detectlabel.setPixmap(pix_det)

    def stop_detect(self):
        """停止检测"""
        if self.timer.isActive():
            self.timer.stop()
        if self.timer1.isActive():
            self.timer1.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        # 清空显示标签
        self.oriVideoLabel.clear()
        self.oriVideoLabel.setText("原始画面")
        self.detectlabel.clear()
        self.detectlabel.setText("检测结果")
        # 日志输出
        self.outputField.append(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - 检测中断！')
        self.file_path = None


if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)
    window = MyWindow()
    window.show()
    sys.exit(app.exec())