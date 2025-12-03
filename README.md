# College Attendance Manager

A modern, face recognition-based attendance management system for educational institutions. This application uses advanced computer vision and machine learning to automatically recognize students and mark their attendance in real-time.

## 📋 Table of Contents

- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [How It Works](#how-it-works)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **Real-time Face Recognition**: Automatically detects and recognizes students using their registered photos
- **Automatic Attendance Marking**: Marks attendance when a recognized student appears in front of the camera
- **Student Registration**: Easy-to-use interface for registering new students with their photos
- **Daily Attendance Records**: Generates CSV files for each day with detailed attendance logs
- **Statistics Dashboard**: View attendance statistics, trends, and summaries
- **Modern Dark UI**: Beautiful, user-friendly interface with a modern dark theme
- **Multi-Camera Support**: Switch between different camera sources
- **Secure Admin Access**: Password-protected admin settings
- **Export Functionality**: Export attendance records and statistics

## 💻 System Requirements

- **Operating System**: Windows 10/11
- **Python**: Python 3.8 or higher
- **Camera**: Webcam or USB camera connected to your computer
- **RAM**: Minimum 4GB (8GB recommended for better performance)
- **Storage**: At least 500MB free space for dependencies and data

## 🚀 Installation

### Step 1: Install Python

1. Download Python from [python.org](https://www.python.org/downloads/)
2. During installation, **check the box** "Add Python to PATH"
3. Verify installation by opening Command Prompt and typing:
   ```bash
   python --version
   ```

### Step 2: Install Dependencies

You have two options to install dependencies:

#### Option A: Using the Batch File (Recommended for Windows)

1. Double-click `install_dependencies.bat`
2. The script will automatically install all required packages
3. Wait for the installation to complete (may take 5-10 minutes)
4. The script will verify the installation at the end

#### Option B: Using pip Manually

1. Open Command Prompt in the project directory
2. Run:
   ```bash
   pip install -r requirements.txt
   ```

**Note**: The batch file uses a special installation method for `dlib` (dlib-bin) which avoids the need for CMake and Visual Studio build tools, making installation much easier on Windows.

### Step 3: Run the Application

1. Double-click `Attendence manager.py` or run:
   ```bash
   python "Attendence manager.py"
   ```

## 🔧 How It Works

### Architecture Overview

The application uses a multi-threaded architecture to handle camera capture, face recognition, and UI updates simultaneously:

1. **Camera Manager Thread**: Continuously captures frames from the webcam
2. **Recognition Worker Thread**: Processes frames to detect and recognize faces
3. **Main UI Thread**: Updates the interface and handles user interactions

### Face Recognition Process

1. **Registration Phase**:
   - When a student is registered, their photo is captured
   - The system detects the face in the image
   - A 128-dimensional face encoding is generated using deep learning
   - The encoding is stored along with the student's name and ID

2. **Recognition Phase**:
   - Live camera frames are captured continuously
   - Faces are detected in each frame using the HOG (Histogram of Oriented Gradients) model
   - Face encodings are generated for detected faces
   - The system compares these encodings with stored encodings using Euclidean distance
   - If a match is found (within tolerance threshold), the student is identified
   - Attendance is automatically marked in the daily CSV file

3. **Attendance Tracking**:
   - Each recognized student is logged with:
     - Name
     - Student ID
     - Timestamp (time of recognition)
     - Status (Present)
   - Duplicate entries for the same day are prevented
   - Data is stored in CSV format: `attendance_YYYY-MM-DD.csv`

### Key Components

- **Face Encoding**: A mathematical representation of facial features (128 numbers)
- **Recognition Tolerance**: 0.55 (lower = stricter matching)
- **Frame Processing**: Recognition runs on downscaled frames (320x240) for performance
- **Thread Safety**: All face recognition operations are serialized using locks to prevent crashes

## 📖 Usage Guide

### First Time Setup

1. **Default Admin Credentials**:
   - Username: `admin`
   - Password: `123456`
   - **Important**: Change this password immediately in Settings!

2. **Register Students**:
   - Click the **"Register"** button
   - Enter student's full name and ID
   - Position the student in front of the camera
   - Click **"Capture"** to take their photo
   - Click **"Save"** to register them

### Daily Operations

1. **Start the Application**: Run `Attendence manager.py`
2. **Camera Setup**: The application will automatically detect and use your default camera
3. **Automatic Recognition**: Students standing in front of the camera will be automatically recognized
4. **View Records**: Click **"Records"** to view attendance for any date
5. **Check Statistics**: Click **"Statistics"** to see attendance trends and summaries

### Main Interface

- **Left Panel**: Live camera feed with face detection boxes
- **Right Panel**: 
  - Student information (name, ID, photo)
  - Recent activity log
- **Top Bar**: Status indicator and action buttons

### Buttons and Features

- **Register**: Add new students to the system
- **Records**: View and export daily attendance records
- **Statistics**: View attendance statistics and trends
- **Settings**: 
  - Change admin password
  - Rebuild face encodings cache
  - Open data folders

### Viewing Attendance Records

1. Click **"Records"** button
2. Use date navigation (◀ ▶) or enter a date manually
3. Search by name or ID using the search box
4. Click column headers to sort
5. Export filtered or full CSV using the export button

### Statistics Dashboard

- **Total Students**: Number of registered students
- **Today's Attendance**: Number of students marked present today
- **Last 7 Days**: Total attendance over the past week
- **Bar Chart**: Visual representation of daily attendance
- **Summary**: Detailed breakdown with averages

## 📁 Project Structure

```
try/
├── Attendence manager.py    # Main application file
├── config.json             # Configuration (camera index, admin credentials)
├── encodings.pkl           # Face encodings cache (auto-generated)
├── attendance.log          # Application log file (auto-generated)
├── requirements.txt        # Python dependencies list
├── install_dependencies.bat # Windows installation script
├── README.md               # This file
├── db/                     # Student photos database
│   └── [Name]-[ID].jpg    # Registered student photos
└── attendance/             # Daily attendance CSV files
    └── attendance_YYYY-MM-DD.csv
```

### File Descriptions

- **`Attendence manager.py`**: Main application with all UI and logic
- **`config.json`**: Stores camera settings and encrypted admin password
- **`encodings.pkl`**: Binary file containing face encodings for fast recognition
- **`db/`**: Folder containing student registration photos (format: `Name-ID.jpg`)
- **`attendance/`**: Folder containing daily attendance CSV files

## 🔬 Technical Details

### Dependencies

- **dlib-bin**: Pre-built dlib library (face detection and encoding)
- **face-recognition**: High-level face recognition API
- **face-recognition-models**: Pre-trained models for face recognition
- **opencv-python**: Computer vision library for camera and image processing
- **Pillow**: Image processing and manipulation
- **numpy**: Numerical operations for face encoding comparisons

### Recognition Algorithm

1. **Face Detection**: Uses HOG (Histogram of Oriented Gradients) detector
2. **Face Encoding**: Uses a pre-trained deep neural network to generate 128-dimensional vectors
3. **Matching**: Uses Euclidean distance to compare encodings
4. **Threshold**: Matches within 0.55 distance are considered the same person

### Performance Optimizations

- **Frame Downscaling**: Recognition runs on 320x240 frames for speed
- **Recognition Intervals**: 
  - Active: 1.5 seconds (when faces detected)
  - Idle: 3.0 seconds (when no faces)
- **Threading**: Separate threads for camera capture, recognition, and UI
- **Queue System**: Prevents frame buffer overflow
- **Encoding Cache**: Pre-computed encodings stored in `encodings.pkl`

### Security Features

- **Password Hashing**: Admin passwords use PBKDF2 with 150,000 iterations
- **Salt**: Each password has a unique random salt
- **Secure Storage**: Passwords never stored in plain text

## 🐛 Troubleshooting

### Camera Not Working

- **Problem**: "Camera: not available" message
- **Solutions**:
  - Check if camera is connected and not used by another application
  - Try changing camera index in Settings
  - Restart the application
  - Check Windows camera permissions

### Face Recognition Not Working

- **Problem**: Students not being recognized
- **Solutions**:
  - Ensure good lighting
  - Student should face the camera directly
  - Check if student is registered (verify in `db/` folder)
  - Rebuild encodings in Settings → "Rebuild encodings from DB images"
  - Ensure student photo quality is good (clear, well-lit, front-facing)

### Installation Errors

- **Problem**: `dlib` installation fails
- **Solutions**:
  - Use the provided `install_dependencies.bat` (uses pre-built dlib-bin)
  - Ensure Python is added to PATH
  - Try running Command Prompt as Administrator
  - Check internet connection

- **Problem**: `pip` command not found
- **Solutions**:
  - Reinstall Python and check "Add to PATH"
  - Use `python -m pip` instead of `pip`

### Performance Issues

- **Problem**: Application runs slowly
- **Solutions**:
  - Close other applications using the camera
  - Reduce camera resolution in code (modify `PREFERRED_WIDTH` and `PREFERRED_HEIGHT`)
  - Ensure adequate RAM (8GB+ recommended)
  - Check CPU usage (face recognition is CPU-intensive)

### Attendance Not Saving

- **Problem**: Attendance not appearing in records
- **Solutions**:
  - Check if `attendance/` folder exists and is writable
  - Verify student was recognized (check activity log)
  - Check log file for errors
  - Ensure student ID matches exactly

## 📝 Notes

- **First Recognition**: The first time a student is recognized each day, attendance is automatically marked
- **Duplicate Prevention**: The system prevents marking the same student twice on the same day
- **Photo Quality**: For best results, registration photos should be:
  - Well-lit
  - Front-facing
  - Clear and in focus
  - Show only one person
- **Recognition Accuracy**: Depends on:
  - Lighting conditions
  - Camera quality
  - Face angle (best when facing camera)
  - Similarity to registration photo

## 🔄 Maintenance

### Regular Tasks

1. **Backup Data**: Regularly backup the `db/` and `attendance/` folders
2. **Review Logs**: Check `attendance.log` for errors
3. **Rebuild Encodings**: If recognition becomes inaccurate, rebuild encodings in Settings
4. **Update Dependencies**: Periodically update packages for security and performance

### Data Management

- **Student Photos**: Stored in `db/` folder (can be manually added/removed)
- **Attendance Records**: CSV files in `attendance/` folder (can be exported and archived)
- **Encodings Cache**: Automatically regenerated when students are added/removed

## 📞 Support

For issues or questions:
1. Check the log file (`attendance.log`) for error messages
2. Review the Troubleshooting section above
3. Verify all dependencies are correctly installed
4. Ensure camera and system meet requirements

## 📄 License

This project is provided as-is for educational and institutional use.

---

**Version**: 1.0  
**Last Updated**: 2024  
**Author**: College Attendance Manager Team

