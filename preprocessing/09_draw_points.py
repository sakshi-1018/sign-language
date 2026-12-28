import cv2
import mediapipe as mp

holistic = mp.solutions.holistic
draw = mp.solutions.drawing_utils

frame = cv2.imread("sample_frame.jpg")
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV is BGR, MediaPipe wants RGB

with holistic.Holistic(static_image_mode=True) as model:
    result = model.process(rgb)

draw.draw_landmarks(frame, result.pose_landmarks, holistic.POSE_CONNECTIONS)
draw.draw_landmarks(frame, result.left_hand_landmarks, holistic.HAND_CONNECTIONS)
draw.draw_landmarks(frame, result.right_hand_landmarks, holistic.HAND_CONNECTIONS)

cv2.imwrite("sample_points.jpg", frame)

print("Body found:", result.pose_landmarks is not None)
print("Left hand found:", result.left_hand_landmarks is not None)
print("Right hand found:", result.right_hand_landmarks is not None)