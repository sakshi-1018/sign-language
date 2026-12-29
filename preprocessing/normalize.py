import numpy as np

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

def normalize(points, mask):
    points, mask = points.copy(), mask.copy()
    mask[:, 25:33] = False   # knees/ankles are off-screen guesses

    seen = mask[:, LEFT_SHOULDER] & mask[:, RIGHT_SHOULDER]
    if not seen.any():
        raise ValueError("No shoulders found in this video")

    left = points[seen, LEFT_SHOULDER, :2]
    right = points[seen, RIGHT_SHOULDER, :2]

    # One center and one size for the whole video, so movement is kept
    center = np.median((left + right) / 2, axis=0)
    width = np.median(np.linalg.norm(left - right, axis=1))

    points[:, :, :2] -= center
    points /= width
    points[~mask] = 0        # missing points stay zero
    return points, mask

if __name__ == "__main__":
    data = np.load("outputs/yellow.npz")
    points, mask = normalize(data["keypoints"], data["mask"])

    print("Left shoulder: ", points[0, LEFT_SHOULDER, :2])
    print("Right shoulder:", points[0, RIGHT_SHOULDER, :2])