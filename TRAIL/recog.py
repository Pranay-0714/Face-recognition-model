import cv2

recog = cv2.face.LBPHFaceRecognizer_create()
recog.read("trained.yml")

camera = cv2.VideoCapture(0)

cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

names = {
    1 : "Punekar Spotted"
}

while True:
    ret, frame = camera.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(10, 10))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        face = gray[y:y+h, x:x+w]
        label, confidence = recog.predict(face)
        print(label, confidence)
        if confidence < 50:
            person_name = names[label]
        else:
            person_name = "Unknown"
        
        cv2.putText(frame, person_name, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows() 