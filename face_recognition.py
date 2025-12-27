import cv2
import os
import urllib.request
import numpy as np

# URL for Haar cascade
cascade_url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
cascade_path = 'haarcascade_frontalface_default.xml'

# Download the cascade if not present
if not os.path.exists(cascade_path):
    urllib.request.urlretrieve(cascade_url, cascade_path)

# Load the Haar cascade
face_cascade = cv2.CascadeClassifier(cascade_path)

# Initialize face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Function to get images and labels from training data
def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg') or f.endswith('.png')]
    faces = []
    ids = []
    for image_path in image_paths:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces_detected:
            faces.append(gray[y:y+h, x:x+w])
            ids.append(int(os.path.split(image_path)[-1].split('.')[0]))  # Assuming filename is id.jpg
    return faces, ids

# Train the recognizer if training data exists
training_data_path = 'training_data'
if os.path.exists(training_data_path):
    faces, ids = get_images_and_labels(training_data_path)
    if faces:
        recognizer.train(faces, np.array(ids))
        print("Training completed.")
    else:
        print("No faces found in training data.")
else:
    print("Training data folder not found. Place images in 'training_data' folder with filenames as id.jpg")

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
        # Recognize if trained
        if os.path.exists(training_data_path):
            id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
            if confidence < 100:
                cv2.putText(frame, f"ID: {id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            else:
                cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.imshow('Face Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
