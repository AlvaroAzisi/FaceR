import cv2
import os
import urllib.request
import winsound
from datetime import datetime
from generate_sound import play_presensi_sound

# URL for Haar cascade
cascade_url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
cascade_path = 'haarcascade_frontalface_default.xml'

# Download the cascade if not present
if not os.path.exists(cascade_path):
    urllib.request.urlretrieve(cascade_url, cascade_path)

# Load the Haar cascade
face_cascade = cv2.CascadeClassifier(cascade_path)

# Load the trained model
if os.path.exists('trainer.yml'):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read('trainer.yml')
else:
    print("Trainer model not found. Run 2_latih_model.py first.")
    exit()

# Load names
names = {}
if os.path.exists('names.txt'):
    with open('names.txt', 'r') as f:
        for line in f:
            id, name = line.strip().split(':')
            names[int(id)] = name
else:
    print("Names file not found.")
    exit()

# Attendance log
attended = set()
log_file = 'attendance_log.txt'

# Load existing attended for today
today = datetime.now().strftime('%Y-%m-%d')
if os.path.exists(log_file):
    with open(log_file, 'r') as f:
        for line in f:
            if line.startswith(today):
                parts = line.strip().split(',')
                if len(parts) > 1:
                    attended.add(parts[1])

# Start video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
        if confidence < 50:  # Adjust threshold
            name = names.get(id, "Unknown")
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            if name not in attended and name != "Unknown":
                attended.add(name)
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                with open(log_file, 'a') as f:
                    f.write(f"{timestamp},{name}\n")
                # Play sound
                play_presensi_sound()
                print(f"Attendance saved for {name}")
        else:
            cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            # Play sound for absent/unknown
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)

    cv2.imshow('Attendance System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
