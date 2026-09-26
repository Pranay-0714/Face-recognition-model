# Linear Binary Pattern Histogram

import os
import cv2
import numpy as np

faces_list = []
label = []
recog = cv2.face.LBPHFaceRecognizer_create()

for filename in os.listdir('Photos'):
    image = cv2.imread(os.path.join('Photos', filename))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        faces_list.append(face)
        label.append(1)
    
recog.train(faces_list, np.array(label))
# print(len(faces_list))
# print(len(label))
recog.save("trained.yml")