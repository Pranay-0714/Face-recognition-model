@echo off
cd /d "%~dp0"
echo Starting Face Recognition Studio (YuNet + SFace)...
echo.

if not exist "models\face_detection_yunet_2023mar.onnx" (
    echo Downloading pretrained OpenCV Zoo models...
    python cli.py download-models
    if errorlevel 1 (
        echo Failed to download models. Check your internet connection.
        pause
        exit /b 1
    )
)

python -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo If Streamlit is missing, run: python -m pip install -r requirements-ui.txt
    pause
)
