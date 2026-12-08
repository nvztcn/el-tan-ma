# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 15:36:12 2026

@author: 1108n
"""

import cv2
import mediapipe as mp
import platform
from pathlib import Path

model = Path.home() / "GoruntuIsleme/gesture_recognizer.task"
vision = mp.tasks.vision
ayarlar = vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
    num_hands=2
)
tanima = vision.GestureRecognizer.create_from_options(ayarlar)

if platform.system() == "Darwin":
    kamera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
elif platform.system() == "Windows":
    kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        kamera.release()
        kamera = cv2.VideoCapture(0, cv2.CAP_MSMF)
else:
    kamera = cv2.VideoCapture(0)

baglantilar = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

try:
    while True:
        durum, kare = kamera.read()
        if not durum:
            print("Kamera goruntusu alinamadi")
            break
        kare = cv2.flip(kare, 1)
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        resim = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        sonuc = tanima.recognize(resim)
        h, w = kare.shape[:2]

        for el in sonuc.hand_landmarks:
            noktalar = [(int(n.x*w), int(n.y*h)) for n in el]
            for a, b in baglantilar:
                cv2.line(kare, noktalar[a], noktalar[b], (255,255,255), 2)
            for nokta in noktalar:
                cv2.circle(kare, nokta, 5, (0,255,0), -1)
        for i, hareket in enumerate(sonuc.gestures):
            if hareket:
                cv2.putText(kare, hareket[0].category_name,
                            (20,40+i*40), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0,255,0), 2)

        cv2.imshow("El Tanima Testi", kare)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
finally:
    kamera.release()
    tanima.close()
    cv2.destroyAllWindows()

