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
import keras
import cv2
from keras.models import model_from_json
from keras.preprocessing import image
from keras.preprocessing.image import ImageDataGenerator

import numpy as np

model = model_from_json(open(r"C:\Users\adish\PycharmProjects\NEW\emotion\FER\src\model\facial_expression_model_structure.json", "r").read())
model.load_weights(r'C:\Users\adish\PycharmProjects\NEW\emotion\FER\src\model\facial_expression_model_weights.h5')  # load weights
face_cascade = cv2.CascadeClassifier(r'C:\Users\adish\PycharmProjects\NEW\emotion\FER\src\model\haarcascade_frontalface_default.xml')
vs = cv2.VideoCapture(1)
writer = None
(W, H) = (None, None)
import winsound
listop = []
listra = []
counti = 0
emotions = ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')
fontFace = cv2.FONT_HERSHEY_SIMPLEX
fontScale = .7
thickness = 2
lineType = cv2.LINE_AA # For smoother lines

def rec_face_image(vs):
    detected_name = []
    idddss = vs.split('/')
    ap = argparse.ArgumentParser()
    data = pickle.loads(open(r'faces.pickles', "rb").read())# load the input image and convert it from BGR to RGB
    image = cv2.imread(vs)
    # print(image)
    h, w, ch = image.shape

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb,
                                            model='hog', )
    encodings = face_recognition.face_encodings(rgb, boxes)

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

    ret, img = vs.read()

    # img = cv2.imread('../11.jpg')
    # cv2.imwrite(str(i)+".jpg",img)


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # print(faces) #locations of detected faces
    emotion = None


    counti = counti + 1
    (grabbed, frame) = vs.read()
    _, frame = vs.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2)
    status=True
    if len(faces)==0:
        status=False


    for (x, y, w, h) in faces:

        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)  # draw rectangle to main image

        detected_face = img[int(y):int(y + h), int(x):int(x + w)]  # crop detected face
        detected_face = cv2.cvtColor(detected_face, cv2.COLOR_BGR2GRAY)  # transform to gray scale
        detected_face = cv2.resize(detected_face, (48, 48))  # resize to 48x48

        img_pixels = image.img_to_array(detected_face)
        img_pixels = np.expand_dims(img_pixels, axis=0)

        img_pixels /= 255  # pixels are in scale of [0, 255]. normalize all pixels in scale of [0, 1]

        predictions = model.predict(img_pixels)  # store probabilities of 7 expressions

        # find max indexed array 0: angry, 1:disgust, 2:fear, 3:happy, 4:sad, 5:surprise, 6:neutral
        max_index = np.argmax(predictions[0])

        emotion = emotions[max_index]
        cv2.putText(img, emotion, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        cropped_image = frame[y:y+h, x:x+w]
        cv2.imwrite("face.png",cropped_image)
        names=rec_face_image(r"C:\Users\adish\PycharmProjects\NEW\face_recognition\face.png")
        print(names,"names")
        if len(names)>0:
            status=False
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            color = (0, 255, 0, 0)

            # loaded_model = load_model(r'emo_output_graph.h5')
            # face_resized = cv2.resize(cropped_image, (224, 224))
            # image_resize = face_resized.astype("float") / 255.0
            # image_resize= np.expand_dims(image_resize, axis=0)
            # predict = loaded_model.predict(image_resize, verbose=0)[0]
            # emotion_label = emotion[np.argmax(predict)]
            cv2.putText(frame, f"{names[0]} - {emotion}", (x, y - 5), fontFace, fontScale, color, thickness, lineType)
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
