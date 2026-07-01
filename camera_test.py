import cv2
import time

print("--- STARTING ISOLATION TEST ---")
# Test 1: DirectShow (Windows Default)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Testing DirectShow Index 0...", "SUCCESS" if cap.isOpened() else "FAILED")
if cap.isOpened(): cap.release()

# Test 2: Standard MSMF backend
cap = cv2.VideoCapture(0)
print("Testing MSMF Index 0.......", "SUCCESS" if cap.isOpened() else "FAILED")
if cap.isOpened(): cap.release()

# Test 3: Camera Index 1 (In case of virtual/secondary cams)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
print("Testing DirectShow Index 1...", "SUCCESS" if cap.isOpened() else "FAILED")
if cap.isOpened(): cap.release()