import cv2

print("Testing Camera Index 0...")
cap0 = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if cap0.isOpened():
    ret, frame = cap0.read()
    print(f"Index 0 Opened Successfully: {ret}")
    cap0.release()
else:
    print("Index 0 Failed.")

print("\nTesting Camera Index 1...")
cap1 = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if cap1.isOpened():
    ret, frame = cap1.read()
    print(f"Index 1 Opened Successfully: {ret}")
    cap1.release()
else:
    print("Index 1 Failed.")