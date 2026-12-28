import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# A few face points: nose, lips, eyebrows, eyelids
FACE = [1, 13, 14, 61, 291, 70, 105, 107, 336, 334, 300, 159, 145, 386, 374]

def get_points(landmarks, total, width, height, keep=None):
    """Turn one body part into numbers. Zeros + False if not found."""
    if landmarks is None:
        return np.zeros((total, 3)), np.zeros(total, dtype=bool)
    lm = landmarks.landmark
    ids = keep if keep else range(total)
    xyz = np.array([[lm[i].x * width, lm[i].y * height, lm[i].z * width] for i in ids])
    return xyz, np.ones(total, dtype=bool)

def extract(video_path):
    video = cv2.VideoCapture(str(video_path))
    all_points, all_masks = [], []
    with mp.solutions.holistic.Holistic(static_image_mode=False) as model:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            r = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            parts = [
                get_points(r.pose_landmarks, 33, w, h),
                get_points(r.left_hand_landmarks, 21, w, h),
                get_points(r.right_hand_landmarks, 21, w, h),
                get_points(r.face_landmarks, len(FACE), w, h, FACE),
            ]
            all_points.append(np.concatenate([p for p, m in parts]))
            all_masks.append(np.concatenate([m for p, m in parts]))
    video.release()
    return np.array(all_points, dtype=np.float32), np.array(all_masks)

if __name__ == "__main__":
    path = "datasets/INCLUDE/raw_videos/Colours/50. Yellow/MVI_5194.MOV"
    points, mask = extract(path)

    Path("outputs").mkdir(exist_ok=True)
    np.savez_compressed("outputs/yellow.npz", keypoints=points, mask=mask)

    print("Shape:", points.shape)
    print("Frames with left hand:", mask[:, 33].sum())
    print("Frames with right hand:", mask[:, 54].sum())