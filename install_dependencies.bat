@echo off
echo ========================================
echo College Attendance Manager
echo Dependency Installation Script
echo ========================================
echo.

echo This script will install all required dependencies for the
echo College Attendance Manager application.
echo.
echo IMPORTANT: Make sure Python is installed and added to PATH.
echo.
pause

echo.
echo Step 1: Installing dlib-bin (pre-built wheel, no CMake needed)...
echo.
pip install --user dlib-bin
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dlib-bin
    echo Please check your Python installation and internet connection.
    pause
    exit /b 1
)
echo [SUCCESS] dlib-bin installed successfully
echo.

echo Step 2: Installing face-recognition without dependencies...
echo.
pip install --user face-recognition --no-deps
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install face-recognition
    pause
    exit /b 1
)
echo [SUCCESS] face-recognition installed successfully
echo.

echo Step 3: Installing face-recognition-models...
echo.
pip install --user face-recognition-models
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install face-recognition-models
    pause
    exit /b 1
)
echo [SUCCESS] face-recognition-models installed successfully
echo.

echo Step 4: Installing remaining dependencies...
echo.
pip install --user opencv-python Pillow numpy
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install some dependencies
    pause
    exit /b 1
)
echo [SUCCESS] All dependencies installed successfully
echo.

echo ========================================
echo Installation completed successfully!
echo ========================================
echo.

echo Verifying installation...
python -c "import dlib; import face_recognition; import cv2; import PIL; import numpy; print('[SUCCESS] All packages imported successfully!')"
if errorlevel 1 (
    echo.
    echo [WARNING] Some packages may not be working correctly
    echo Please check the error messages above.
) else (
    echo.
    echo [SUCCESS] All packages are working correctly!
    echo.
    echo You can now run the application using:
    echo   python "Attendence manager.py"
)

echo.
pause

