import cv2
import numpy as np
import face_recognition
from picamera2 import Picamera2
import serial
import time
import pickle
from libcamera import Transform

# Load trained face encodings
with open("encodings.pickle", "rb") as f:
    data = pickle.loads(f.read())
known_encodings = data["encodings"]
known_names = data["names"]

# Initialize camera
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (1280, 720), "format": "YUV420"},
transform=Transform(vflip=True, hflip=False)
)
picam2.configure(config)
picam2.start()

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Serial setup
ser = serial.Serial('/dev/ttyUSB0', 115200)

def recognize_face(face_roi):
    """Recognize faces using the face_recognition library"""
    try:
        # Convert BGR to RGB
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(
            rgb_face,
            known_face_locations=[(0, face_roi.shape[1], face_roi.shape[0], 0)],
            model="small"  # Faster but slightly less accurate
        )
        
        if face_encodings:
            # Compare with known faces
            matches = face_recognition.compare_faces(known_encodings, face_encodings[0])
            face_distances = face_recognition.face_distance(known_encodings, face_encodings[0])
            best_match_index = np.argmin(face_distances)
            
            if matches[best_match_index]:
                return known_names[best_match_index]
    except Exception as e:
        print(f"Recognition error: {e}")
    return "Unknown"

def draw_crosshairs(frame):
    h, w = frame.shape[:2]
    cv2.line(frame, (w//2, 0), (w//2, h), (0, 0, 255), 1)
    cv2.line(frame, (0, h//2), (w, h//2), (0, 0, 255), 1)
    cross_size = 15
    cv2.line(frame, (w//2-cross_size, h//2), (w//2+cross_size, h//2), (0, 255, 0), 2)
    cv2.line(frame, (w//2, h//2-cross_size), (w//2, h//2+cross_size), (0, 255, 0), 2)
    return frame

while True:
    frame = picam2.capture_array("main")
    gray = frame[:720, :]
    bgr = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
    bgr = draw_crosshairs(bgr)
    
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(100, 100))
    
    for (x, y, w, h) in faces:
        face_roi = bgr[y:y+h, x:x+w]
        name = recognize_face(face_roi)
        
        x_offset = (x + w//2) - 640
        y_offset = (y + h//2) - 360
        
        # Only process if recognized as Avinash
        if name == "Avinash":
            print(f"AVINASH DETECTED | X: {x_offset:4d} | Y: {y_offset:4d} | W: {w:4d} | H: {h:4d}")
            ser.write(f"{x_offset},{y_offset},{w},{h}\n".encode('utf-8'))
            
            # Green box for Avinash
            cv2.rectangle(bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(bgr, "Avinash", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        else:
            # Red box for others
            cv2.rectangle(bgr, (x, y), (x+w, y+h), (0, 0, 255), 1)
            cv2.putText(bgr, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
    
    cv2.imshow("Face Tracking", bgr)
    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()
picam2.stop()
ser.close()