import numpy as np
import subprocess
import time
import cv2
import face_recognition
import argparse
import pickle
import cv2
import os
import face_recognition
import face_recognition
import argparse
import pickle
from tensorflow.keras.models import load_model
import cv2

vs = cv2.VideoCapture(1)

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

writer = None
(W, H) = (None, None)

# loop over frames from the video file
import winsound
listop = []
listra = []
counti = 0
labels=['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
# Define the coordinates for the bottom-left corner of the text
# (x, y) where x is the horizontal position from the left, and y is the vertical position from the top
 # Example: 50 pixels from left, 100 pixels from top

# Define font properties
fontFace = cv2.FONT_HERSHEY_SIMPLEX
fontScale = .7
 # Green color in BGR format
thickness = 2
lineType = cv2.LINE_AA # For smoother lines


def rec_face_image(vs):
    detected_name = []
    idddss = vs.split('/')

    ap = argparse.ArgumentParser()

    data = pickle.loads(open(r'faces.pickles', "rb").read())

    # load the input image and convert it from BGR to RGB
    image = cv2.imread(vs)
    # print(image)
    h, w, ch = image.shape

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # detect the (x, y)-coordinates of the bounding boxes corresponding
    # to each face in the input image, then compute the facial embeddings
    # for each face
    boxes = face_recognition.face_locations(rgb,
                                            model='hog', )
    encodings = face_recognition.face_encodings(rgb, boxes)

    # initialize the list of names for each face detected
    names = []

    # loop over the facial embeddings
    for encoding in encodings:
        # attempt to match each face in the input image to our known
        # encodings
        matches = face_recognition.compare_faces(data["encodings"],
                                                 encoding, tolerance=0.5)
        name = "Unknown"
        print(matches)

        # check to see if we have found a match
        if True in matches:
            # find the indexes of all matched faces then initialize a
            # dictionary to count the total number of times each face
            # was matched
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}

            # loop over the matched indexes and maintain a count for
            # each recognized face face
            for i in matchedIdxs:

                name = data["names"][i]
                counts[name] = counts.get(name, 0) + 1
                print(name, "================")
                if name not in detected_name:
                    detected_name.append(name)
            print(counts, " rount ")
            # determine the recognized face with the largest number of
            # votes (note: in the event of an unlikely tie Python will
            # select first entry in the dictionary)

            name = max(counts, key=counts.get)
            print("result1111111", name)

    return detected_name
countlist=[]




while True:






    counti = counti + 1
    (grabbed, frame) = vs.read()
    _, frame = vs.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2)
    status=True
    if len(faces)==0:
        status=False
    for (x, y, w, h) in faces:

        cropped_image = frame[y:y+h, x:x+w]
        cv2.imwrite("face.png",cropped_image)




        names=rec_face_image(r"C:\Users\adish\PycharmProjects\NEW\face_recognition\face.png")
        print(names,"names")
        if len(names)>0:
            status=False
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            color = (0, 255, 0, 0)

            loaded_model = load_model(r'emo_output_graph.h5')
            face_resized = cv2.resize(cropped_image, (224, 224))
            image_resize = face_resized.astype("float") / 255.0
            image_resize= np.expand_dims(image_resize, axis=0)
            predict = loaded_model.predict(image_resize, verbose=0)[0]
            emotion_label = labels[np.argmax(predict)]
            cv2.putText(frame, f"{names[0]} - {emotion_label}", (x, y - 5), fontFace, fontScale, color, thickness, lineType)
        else:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            color = (0, 255, 0, 0)
            cv2.putText(frame, "Unknown", (x, y - 5), fontFace, fontScale, color, thickness, lineType)


    if status:
        countlist.append(1)
    else:
        countlist=[]
    if len(countlist)>=10:
        countlist=[]
        winsound.Beep(3000, 2000)





    print("==> ", counti, grabbed)
    # if the frame was not grabbed, then we have reached the end
    # of the stream
    if not grabbed:
        break
    # if the frame dimensions are empty, grab them
    if W is None or H is None:
        (H, W) = frame.shape[:2]

    cv2.imshow('video', frame)
    if cv2.waitKey(33) == 27:
        break
vs.release()
