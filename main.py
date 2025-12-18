import cv2
import tensorflow as tf
from load_model import load_model
from frame_processing import convert_frame_to_tensor
from vehicle_detection import detect_vehicles
from road_line_detection import frame_processor
from road_line_detection2 import draw_lines

VIDEO_NAME = "./videos/video_6.mp4"

window_name = "Video"
detector = load_model()

cap = cv2.VideoCapture(VIDEO_NAME)

if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()
    
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.resizeWindow(window_name, 1000, 700)

while True:
    ret, frame = cap.read()

    if not ret:
        break  

    input_tensor = convert_frame_to_tensor(frame)
    
    detections = detector(input_tensor)
    detect_vehicles(frame, detections)

    # line detection
    # Line detection works fine on video_3. On the other videos it doesn't work because of 
    # the dashed lines. The algorithm must be optimized
    result = frame_processor(frame)
    # result = draw_lines(frame)

    cv2.imshow(window_name, result)

    key = cv2.waitKey(25)

    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()