## Real-Time Vehicle and Road Line Detection

![alt text](./readme_media/img.png)

This project performs **real-time vehicle detection** and **road lane line detection** on video frames using a **pre-trained TensorFlow Hub model** and classic computer vision techniques. It uses OpenCV for video processing and drawing, and TensorFlow / TensorFlow Hub for object detection.

### Features
- **Real-time vehicle detection**
  - Uses a pre-trained object detection model from **TensorFlow Hub**
  - Detects vehicles from the COCO dataset: **bicycle, car, motorcycle, airplane, bus, train, truck, boat**
  - Draws bounding boxes and class labels with confidence scores
- **Road lane detection**
  - Detects lane lines using Canny edge detection + Hough transform
  - Works **well on continuous (solid) lane lines**
  - Currently **not robust on dashed lane lines** (see Known Limitations)
- **Video support**
  - Processes frames from a video file
  - Easily extendable to webcam or other video sources

---

## Demo
- Demo 1 - [Watch the video here](https://youtu.be/3K_imTMkCH4)
- Demo 2 - [Watch the video here](https://youtu.be/jbf7fz0dAbQ) 

## Project Structure

- **`main.py`**: Entry point; loads the model, reads video frames, runs vehicle and lane detection, and displays results.
- **`vehicle_detection.py`**: Vehicle filtering & drawing logic (COCO label IDs, thresholding, bounding boxes, labels).
- **`road_line_detection.py`**: Lane detection pipeline (region of interest, Canny, Hough transform, lane averaging, drawing).
- **`load_model.py`**: Loads the pre-trained TensorFlow Hub detection model.  
- **`frame_processing.py`**: Converts OpenCV frames to tensors suitable for the detection model.
- **`videos/`**: Folder containing input video files.

---

## Libraries Used

- **OpenCV**: Video capture, frame processing, drawing.
- **TensorFlow**: Model execution and tensor operations.
- **TensorFlow Hub**: Loading the pre-trained object detection model.
- **NumPy**: Numerical operations for line averaging, masks, and geometry.

---

You can install them with:

pip install opencv-python tensorflow tensorflow-hub numpy

## Usage

- **1. Set the input video**

Create "videos" folder in the root directory and some videos from car dashcam

In `main.py`, update the path if needed:

VIDEO_NAME = "./videos/video_6.mp4"

- **2. Run the script**
python main.py

- **3. Controls**
A window (e.g. `"Video"`) will display:
The original frame with **vehicle bounding boxes** and labels drawn on it.
**Lane lines** overlayed in green.
Press **`q`** to quit.

---

## Implementation Details

- **Vehicle Detection**
  - Model loaded via `load_model()` (TensorFlow Hub).
    - I tried two model from tensorflow-hub. The first one was "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2" which uses MobileNet V2 neural network. When i tried it I noticed that the model is not very accurate. After some research I found that this is one of his disadvantages. The model is light and very fast, but lacks in accuracy. Then i decided to try another model. I needed model that is accurate and not very large because it will blow up my laptop. I found this model "https://tfhub.dev/tensorflow/efficientdet/d0/1" which uses EfficientDet neural network. By the first run i noticed very big difference the model was more accurate. 
  - Each frame is converted to a tensor using `convert_frame_to_tensor()` from `frame_processing.py`.
  - `vehicle_detection.detect_vehicles(frame, detections)`:
    - Filters detections by **score threshold** (e.g. `0.5`).
    - Keeps only **vehicle-related COCO class IDs** (2–9).
    - Draws bounding boxes and labels (e.g. `"car: 92%"`).

- **Road Line Detection**
  - `road_line_detection.frame_processor(frame)` pipeline:
    - Convert to **grayscale**.
    - Apply **Gaussian blur**.
    - Apply **Canny edge detection**.
    - Apply a **region of interest** mask focusing on the road area.
    - Apply **Hough Line Transform** to detect line segments.
    - Average left and right lanes and draw them with thick green lines over the original frame.

---

## Known Limitations
- **Dashed lane lines**
  - The current Hough-based algorithm is tuned for **solid lane lines**.
  - It **struggles on dashed lane markings**, especially in videos with:
    - Broken or dashed lines
    - Noisy road textures
    - Poor lighting or strong shadows

- **Model and hardware**
  - Real-time performance depends on your **CPU/GPU** and chosen TensorFlow model.
  - Higher resolution videos may reduce FPS.

---

