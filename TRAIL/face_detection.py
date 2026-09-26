import cv2

image = cv2.imread('Photos\WIN_20260907_22_15_10_Pro.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
faces = cascade.detectMultiScale(gray)
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    face = gray[y:y+h, x:x+w]
    cv2.imshow("Cropped Face", face)


cv2.imshow('Face Detection', image)
cv2.waitKey(0)

cv2.destroyAllWindows()