import cv2
import numpy as np
from picamera2 import Picamera2
import serial
import time
from libcamera import Transform
import os
os.environ['DISPLAY'] = ':0'  # Needed even without display
os.environ['PYTHONUNBUFFERED'] = '1'  # For better logging

cv2.setUseOptimized(True)
cv2.setNumThreads(2)  # Reduce CPU load

# Initialize camera with widescreen config (16:9)
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (1280, 720), "format": "YUV420"},  # 16:9 aspect ratio
    transform=Transform(vflip=True, hflip=False)      # Fix upside-down
)
picam2.configure(config)
picam2.start()

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Initialize serial connection
ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
ser.flush()


def draw_crosshairs(frame):
    """Draw centered crosshairs on the frame"""
    h, w = frame.shape[:2]
    # Vertical line (red)
    cv2.line(frame, (w//2, 0), (w//2, h), (0, 0, 255), 1)
    # Horizontal line (red)
    cv2.line(frame, (0, h//2), (w, h//2), (0, 0, 255), 1)
    # Center crosshair (green)
    cross_size = 15
    cv2.line(frame, (w//2-cross_size, h//2), (w//2+cross_size, h//2), (0, 255, 0), 2)
    cv2.line(frame, (w//2, h//2-cross_size), (w//2, h//2+cross_size), (0, 255, 0), 2)
    return frame

def detect_faces(y_plane):
    return face_cascade.detectMultiScale(
        y_plane,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(100, 100),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

while True:
    # Capture and process frame
    frame = picam2.capture_array("main")
    gray = frame[:720, :]  # Y channel
    bgr = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
    
    # Add crosshairs
    bgr = draw_crosshairs(bgr)
    
    # Detect and track faces
    faces = detect_faces(gray)
    for (x, y, w, h) in faces:
        x_offset = (x + w//2) - 640
        y_offset = (y + h//2) - 360
        
        # Print coordinates
        print(f"X: {x_offset:4d} | Y: {y_offset:4d} | W: {w:4d} | H: {h:4d}")
        ser.write(f"{x_offset},{y_offset},{w},{h}\n".encode('utf-8'))
        
        # Format: "x_offset,y_offset,width,height,name\n"
        #data_str = f"{x_offset},{y_offset},{w},{h}\n"
            
        #ser.write(data_str.encode('utf-8'))
        #print(f"Sent: {data_str.strip()}")
        
        # Visual feedback
        cv2.rectangle(bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
        #cv2.putText(bgr, f"X:{x_offset}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)
        #cv2.putText(bgr, f"Y:{y_offset}", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)
    
    cv2.imshow("Face Tracking (16:9)", bgr)
    if cv2.waitKey(1) == ord('q'):
        break

# Cleanup
cv2.destroyAllWindows()
picam2.stop()
ser.close()