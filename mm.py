import os
import cv2
import numpy as np
import pickle
import face_recognition
import winsound
from tensorflow.keras.models import load_model

# 🧩 Optional: Suppress TensorFlow GPU warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# === Load face cascade classifier ===
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# === Load trained models once ===
print("[INFO] Loading face encodings and emotion model...")
data = pickle.loads(open('faces.pickles', "rb").read())
model = load_model('emo_output_graph.h5')

# === Define emotion classes (change if your model has different labels) ===
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# === Start webcam ===
vs = cv2.VideoCapture(0)

# === Font and drawing setup ===
fontFace = cv2.FONT_HERSHEY_SIMPLEX
fontScale = 0.7
thickness = 2
lineType = cv2.LINE_AA

countlist = []

# === Function: Recognize face ===
def recognize_face(image_path):
    detected_name = []
    image = cv2.imread(image_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb, model='hog')
    encodings = face_recognition.face_encodings(rgb, boxes)

    for encoding in encodings:
        matches = face_recognition.compare_faces(data["encodings"], encoding, tolerance=0.5)
        if True in matches:
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}
            for i in matchedIdxs:
                name = data["names"][i]
                counts[name] = counts.get(name, 0) + 1
            name = max(counts, key=counts.get)
            detected_name.append(name)
        else:
            detected_name.append("Unknown")

    return detected_name

print("[INFO] Starting video stream... Press ESC to quit.")

# === Main loop ===
while True:
    ret, frame = vs.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2)

    status = True

    # If no faces found, skip to next frame
    if len(faces) == 0:
        cv2.imshow("Video", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    for (x, y, w, h) in faces:
        cropped_face = frame[y:y+h, x:x+w]
        cv2.imwrite("face.png", cropped_face)

        # === Recognize face ===
        names = recognize_face("face.png")

        # === Emotion prediction (model expects 224x224x3) ===
        face_resized = cv2.resize(cropped_face, (224, 224))
        roi = face_resized.astype("float") / 255.0
        roi = np.expand_dims(roi, axis=0)

        preds = model.predict(roi, verbose=0)[0]
        emotion_label = emotion_labels[np.argmax(preds)]

        # === Display results ===
        if len(names) > 0 and names[0] != "Unknown":
            name = names[0]
            color = (0, 255, 0)
            label = f"{name} ({emotion_label})"
        else:
            color = (0, 0, 255)
            label = f"Unknown ({emotion_label})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10), fontFace, fontScale, color, thickness, lineType)

        status = False

    # === Alert system ===
    if status:
        countlist.append(1)
    else:
        countlist = []

    if len(countlist) >= 10:
        countlist = []
        winsound.Beep(3000, 2000)

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

vs.release()
cv2.destroyAllWindows()
