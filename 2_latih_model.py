import cv2
import os
import numpy as np
import urllib.request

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

# Function to get images and labels from dataset
def get_images_and_labels(dataset_path):
    faces = []
    ids = []
    names = {}
    id_counter = 0

    for person_name in os.listdir(dataset_path):
        person_dir = os.path.join(dataset_path, person_name)
        if os.path.isdir(person_dir):
            names[id_counter] = person_name
            for image_file in os.listdir(person_dir):
                if image_file.endswith('.jpg') or image_file.endswith('.png'):
                    image_path = os.path.join(person_dir, image_file)
                    img = cv2.imread(image_path)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                    for (x, y, w, h) in faces_detected:
                        faces.append(gray[y:y+h, x:x+w])
                        ids.append(id_counter)
            id_counter += 1

    return faces, ids, names

if __name__ == "__main__":
    dataset_path = 'dataset'
    if os.path.exists(dataset_path):
        faces, ids, names = get_images_and_labels(dataset_path)
        if faces:
            recognizer.train(faces, np.array(ids))
            recognizer.save('trainer.yml')
            # Save names mapping
            with open('names.txt', 'w') as f:
                for id, name in names.items():
                    f.write(f"{id}:{name}\n")
            print("Training completed. Model saved as trainer.yml")
        else:
            print("No faces found in dataset.")
    else:
        print("Dataset folder not found. Run 1_pengambilan_data.py first.")
