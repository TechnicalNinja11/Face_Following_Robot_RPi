#!/bin/bash
# Force environment setup
source ~/face_rec/bin/activate
export DISPLAY=:0
export XAUTHORITY=/home/avitek711/.Xauthority

# Wait for camera to be ready
for i in {1..10}; do
    if [ -c /dev/video0 ]; then
        break
    fi
    sleep 1
done

# Run with logging
exec python ~/Desktop/FaceFollow/FaceF.py >> ~/facefollow.log 2>&1
