import cv2
import tensorflow as tf
import numpy as np

def convert_frame_to_tensor(frame):
    rgb_tensor = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(rgb_tensor, dtype=tf.uint8)
    input_tensor = np.expand_dims(input_tensor, axis=0)

    return input_tensor