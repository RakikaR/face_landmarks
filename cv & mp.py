import cv2
import time
import os
import urllib.request
import mediapipe as mp
import csv
import numpy as np

# AUTO-DOWNLOAD MODEL
MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

for file_name, url in MODELS.items():
    if not os.path.exists(file_name):
        print(f"Model '{file_name}' belum ada. Mengunduh...")
        urllib.request.urlretrieve(url, file_name)
        print(f"[{file_name}] berhasil diunduh!")

num_data = 478

landmarks = ['class']
for val in range(1, num_data + 1):
    landmarks += [f'x{val}', f'y{val}', f'z{val}']

NAMA_FILE_CSV = 'dataset_wajah.csv'
with open(NAMA_FILE_CSV, 'w', newline='') as f:
    write = csv.writer(f, delimiter=';')
    write.writerow(landmarks)

# INISIALISASI MODEL
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = mp.tasks.vision.FaceLandmarker
face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    output_face_blendshapes=True
)

# KAMERA
cap = cv2.VideoCapture(0)

cv2.namedWindow("Deteksi & Ekspor CSV", cv2.WINDOW_NORMAL)
pTime = 0

# INISIALISASI GIF & IMAGES
capture_kaget = cv2.VideoCapture("project/kaget.gif")
capture_sad = cv2.VideoCapture("project/sad.gif")
img_senyum = cv2.imread("project/senyum.webp")
img_merem = cv2.imread("project/merem.webp")
frame_counter = 0
prev_ekspresi = ""

with FaceLandmarker.create_from_options(face_options) as face_landmarker:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)

        face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

        h, w, c = frame.shape
        status_ekspresi = "Netral"
        warna_teks = (0, 0, 255)

        if face_result.face_landmarks:
            for face_landmarks in face_result.face_landmarks:
                for landmark in face_landmarks:
                    x_pixel = int(landmark.x * w)
                    y_pixel = int(landmark.y * h)
                    cv2.circle(frame, (x_pixel, y_pixel), 1, (0, 255, 0), -1)

            if face_result.face_blendshapes:
                for blendshapes in face_result.face_blendshapes:
                    scores = {category.category_name: category.score for category in blendshapes}

                    #  Deteksi ekspresi
                    if scores.get('jawOpen', 0) > 0.3 and scores.get('browInnerUp', 0) > 0.3:
                        status_ekspresi = "Kaget"
                        warna_teks = (0, 165, 255)
                    elif scores.get('eyeBlinkLeft', 0) > 0.4 and scores.get('eyeBlinkRight', 0) > 0.4:
                        status_ekspresi = "Tutup_Mata"
                        warna_teks = (255, 255, 0)
                    elif scores.get('mouthSmileLeft', 0) > 0.45 or scores.get('mouthSmileRight', 0) > 0.45:
                        status_ekspresi = "Senyum"
                        warna_teks = (0, 255, 0)
                    elif scores.get('mouthFrownLeft', 0) > 0.1 or scores.get('mouthFrownRight', 0) > 0.1:
                        status_ekspresi = "Sedih"
                        warna_teks = (255, 0, 0)

            # Putar GIF 
            if status_ekspresi == "Kaget":
                if prev_ekspresi != "Kaget":
                    capture_kaget = cv2.VideoCapture("project/kaget.gif")
                    frame_counter = 0

                ret_gif, gif_frame = capture_kaget.read()
                frame_counter += 1
                if not ret_gif or frame_counter >= capture_kaget.get(cv2.CAP_PROP_FRAME_COUNT):
                    frame_counter = 0
                    capture_kaget = cv2.VideoCapture("project/kaget.gif")
                    ret_gif, gif_frame = capture_kaget.read()

                if ret_gif and gif_frame is not None:
                    gw, gh = 250, 200
                    gif_frame = cv2.resize(gif_frame, (gw, gh))
                    frame[0:gh, w-gw:w] = gif_frame

            elif status_ekspresi == "Sedih":
                if prev_ekspresi != "Sedih":
                    capture_sad = cv2.VideoCapture("project/sad.gif")
                    frame_counter = 0

                ret_gif, gif_frame = capture_sad.read()
                frame_counter += 1
                if not ret_gif or frame_counter >= capture_sad.get(cv2.CAP_PROP_FRAME_COUNT):
                    frame_counter = 0
                    capture_sad = cv2.VideoCapture("project/sad.gif")
                    ret_gif, gif_frame = capture_sad.read()

                if ret_gif and gif_frame is not None:
                    gw, gh = 250, 200
                    gif_frame = cv2.resize(gif_frame, (gw, gh))
                    frame[0:gh, w-gw:w] = gif_frame

            elif status_ekspresi == "Senyum":
                img_resized = cv2.resize(img_senyum, (200, 200))
                frame[0:200, w-200:w] = img_resized

            elif status_ekspresi == "Tutup_Mata":
                img_resized = cv2.resize(img_merem, (200, 200))
                frame[0:200, w-200:w] = img_resized

            # Update prev_ekspresi setelah semua logika selesai
            prev_ekspresi = status_ekspresi

            try:
                face = face_result.face_landmarks[0]
                face_row = list(np.array([[landmark.x, landmark.y, landmark.z] for landmark in face]).flatten())
                face_row.insert(0, status_ekspresi)
                with open(NAMA_FILE_CSV, mode='a', newline='') as f:
                    csv_writer = csv.writer(f, delimiter=';', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                    csv_writer.writerow(face_row)
            except Exception as e:
                print(f"Gagal menyimpan ke CSV: {e}")

        cv2.putText(frame, f"Ekspresi: {status_ekspresi}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, warna_teks, 3)

        cTime = time.time()
        fps = 1 / (cTime - pTime) if pTime else 0
        pTime = cTime
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 45), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 255), 3)

        cv2.imshow("Deteksi & Ekspor CSV", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()