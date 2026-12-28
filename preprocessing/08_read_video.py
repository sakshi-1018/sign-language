import cv2

path = "datasets/INCLUDE/raw_videos/Colours/50. Yellow/MVI_5194.MOV"
video = cv2.VideoCapture(path)

fps = video.get(cv2.CAP_PROP_FPS)   # frames per second
count = 0

while True:
    ok, frame = video.read()        # grab the next picture
    if not ok:                      # no pictures left
        break
    if count == 30:                 # save one to look at
        cv2.imwrite("sample_frame.jpg", frame)
    count += 1

video.release()

print("Frames:", count)
print("FPS:", fps)
print("Seconds:", count / fps)
print("Last frame saved at count 30:", count > 30)