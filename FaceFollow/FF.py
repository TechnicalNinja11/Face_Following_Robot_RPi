import cv2
import numpy as np
from picamera2 import Picamera2
import serial
import time
from libcamera import Transform
import RPi.GPIO as GPIO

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
ser = serial.Serial('/dev/ttyUSB0', 115200)

# Setup GPIO for servo
SERVO_PIN = 18
GPIO.setmode(GPIO.BCM)
GPIO.setup(SERVO_PIN, GPIO.OUT)

# Higher PWM frequency for smoother movement (100Hz)
pwm = GPIO.PWM(SERVO_PIN, 100)  # Increased from 50Hz to 100Hz
pwm.start(0)

# Servo control parameters
SERVO_CENTER = 7.5    # Duty cycle for center position (calibrate this)
SERVO_RANGE = 2.5     # How much the servo can move left/right from center
MIN_DUTY = SERVO_CENTER - SERVO_RANGE
MAX_DUTY = SERVO_CENTER + SERVO_RANGE

# Smoothing and movement parameters
DEADZONE = 20         # Pixels where no adjustment is made (reduces jitter)
SMOOTHING_FACTOR = 0.3 # How quickly servo responds (0.1=slow, 0.9=fast)
SPEED_SCALING = 0.005  # How speed scales with distance from center
current_servo_pos = SERVO_CENTER
last_servo_update = time.time()

def set_servo_position(offset, frame_width=1280):
    """Smoothly adjust servo position based on face offset from center"""
    global current_servo_pos, last_servo_update
    
    # Deadzone - don't make small adjustments
    if abs(offset) < DEADZONE:
        return current_servo_pos
    
    # Calculate normalized offset (-1 to 1)
    normalized_offset = offset / (frame_width / 2)
    
    # Scale movement speed based on distance (faster when farther away)
    time_elapsed = time.time() - last_servo_update
    movement_factor = SMOOTHING_FACTOR * (1 + abs(normalized_offset) * SPEED_SCALING / max(0.01, time_elapsed))
    
    # Calculate target position with acceleration limiting
    target_pos = SERVO_CENTER + (normalized_offset * SERVO_RANGE)
    
    # Apply exponential smoothing with speed scaling
    new_pos = current_servo_pos + (target_pos - current_servo_pos) * movement_factor
    
    # Constrain to valid range
    new_pos = max(MIN_DUTY, min(MAX_DUTY, new_pos))
    
    # Update servo
    pwm.ChangeDutyCycle(new_pos)
    current_servo_pos = new_pos
    last_servo_update = time.time()
    
    # Small delay to allow servo to physically move
    time.sleep(0.005)
    
    return new_pos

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

try:
    while True:
        # Capture and process frame
        frame = picam2.capture_array("main")
        gray = frame[:720, :]  # Y channel
        bgr = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
        
        # Add crosshairs
        bgr = draw_crosshairs(bgr)
        
        # Detect and track faces
        faces = detect_faces(gray)
        if len(faces) > 0:
            # Get the largest face (assuming it's the primary target)
            (x, y, w, h) = max(faces, key=lambda f: f[2]*f[3])
            
            # Calculate offsets from center
            x_offset = (x + w//2) - 640
            y_offset = (y + h//2) - 360
            
            # Adjust servo position based on x_offset
            servo_pos = set_servo_position(x_offset)
            
            # Only send data to ESP32 when face is reasonably centered
            if abs(x_offset) < 50:  # Adjust this threshold as needed
                # Print coordinates
                print(f"X: {x_offset:4d} | Y: {y_offset:4d} | W: {w:4d} | H: {h:4d} | Servo: {servo_pos:.1f}")
                ser.write(f"{x_offset},{y_offset},{w},{h}\n".encode('utf-8'))
            
            # Visual feedback
            cv2.rectangle(bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(bgr, f"X:{x_offset}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)
            cv2.putText(bgr, f"Y:{y_offset}", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)
            cv2.putText(bgr, f"Servo: {servo_pos:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(bgr, f"Deadzone: {DEADZONE}px", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        cv2.imshow("Face Tracking (16:9)", bgr)
        if cv2.waitKey(1) == ord('q'):
            break

finally:
    # Cleanup
    cv2.destroyAllWindows()
    picam2.stop()
    ser.close()
    pwm.stop()
    GPIO.cleanup()