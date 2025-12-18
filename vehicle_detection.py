import cv2
import numpy as np

# 2: Bicycle
# 3: Car
# 4: Motorcycle
# 5: Airplane
# 6: Bus
# 7: Train
# 8: Truck
# 9: Boat
VEHICLE_IDS = [2, 3, 4, 5, 6, 7, 8, 9]

COCO_LABELS = { 
    2: 'bicycle', 
    3: 'car', 
    4: 'motorcycle', 
    5: 'airplane', 
    6: 'bus', 
    7: 'train', 
    8: 'truck', 
    9: 'boat',
}

def get_label_name(class_id):
    return COCO_LABELS.get(class_id, 'Unknown')

def detect_vehicles(frame, detections):
    height, width, _ = frame.shape
    min_score_thresh = 0.5

    for i in range(int(detections['num_detections'][0].numpy())):
        score = detections['detection_scores'][0].numpy()[i]
        class_id = detections['detection_classes'][0].numpy()[i]
        
        if score >= min_score_thresh and class_id in VEHICLE_IDS: 
            ymin, xmin, ymax, xmax = detections['detection_boxes'][0].numpy()[i]
            
            top = int(ymin * height)
            left = int(xmin * width)
            bottom = int(ymax * height)
            right = int(xmax * width)
            
            text = f"{get_label_name(class_id)}: {int(score*100)}%"

            color = (0, 255, 0)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            thickness = 2
            org = (left, top - 10)
            
            cv2.putText(frame, text, org, font, 
                   fontScale, color, thickness, cv2.LINE_AA)
