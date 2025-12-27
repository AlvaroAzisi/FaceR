import cv2
import os
import urllib.request

# URL for Haar cascade
cascade_url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
cascade_path = 'haarcascade_frontalface_default.xml'

# Download the cascade if not present
if not os.path.exists(cascade_path):
    urllib.request.urlretrieve(cascade_url, cascade_path)

# Load the Haar cascade
face_cascade = cv2.CascadeClassifier(cascade_path)

# Create dataset directory if not exists
if not os.path.exists('dataset'):
    os.makedirs('dataset')

# Function to capture images for a person
def capture_images(name, num_images=30):
    person_dir = os.path.join('dataset', name)
    if not os.path.exists(person_dir):
        os.makedirs(person_dir)

    cap = cv2.VideoCapture(0)
    count = 0

    print(f"Capturing images for {name}. Press 'c' to capture, 'q' to quit.")

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Images: {count}/{num_images}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        cv2.imshow('Capture Faces', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            if len(faces) > 0:
                face_img = gray[y:y+h, x:x+w]
                img_path = os.path.join(person_dir, f"{name}_{count}.jpg")
                cv2.imwrite(img_path, face_img)
                count += 1
                print(f"Captured {count}/{num_images}")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Finished capturing for {name}")

if __name__ == "__main__":
    name = input("Enter student name: ")
    capture_images(name)
