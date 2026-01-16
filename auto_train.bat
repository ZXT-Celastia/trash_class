@echo off
:: 解决OpenMP库冲突（Windows必加）
set KMP_DUPLICATE_LIB_OK=TRUE
:: 激活Conda环境（替换为你的Anaconda路径和环境名）
set CONDA_PATH=C:\Users\13396\anaconda3
call %CONDA_PATH%\Scripts\activate.bat %CONDA_PATH%\envs\zhuoxingtong
echo 当前激活的环境：%CONDA_DEFAULT_ENV%

:: 第一步：训练YOLOv9
echo.
echo ====================== 开始训练YOLOv9 ======================
python train_yolov9.py

:: 检查YOLOv9训练是否成功（返回码0表示成功）
if %errorlevel% equ 0 (
    echo.
    echo ====================== YOLOv9训练完成，开始训练YOLOv10 ======================
    python train_yolov10.py
) else (
    echo.
    echo ❌ YOLOv9训练失败，终止后续流程
    pause
    exit /b 1
)

:: 检查YOLOv10训练是否成功
if %errorlevel% equ 0 (
    echo.
    echo ✅ YOLOv9和YOLOv10训练全部完成！
) else (
    echo.
    echo ❌ YOLOv10训练失败
)

pause