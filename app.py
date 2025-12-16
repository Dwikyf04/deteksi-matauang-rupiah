import io
import cv2
import pandas as pd
import numpy as np
import streamlit as st
from gtts import gTTS
from ultralytics import YOLO


@st.cache_resource
def load_money_model():
    return YOLO('uang.pt')
try:
    money_model = load_money_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

kamus_uang = {
    "1000": "seribu rupiah",
    "10000": "sepuluh ribu rupiah",
    "100000": "seratus ribu rupiah",
    "2000": "dua ribu rupiah",
    "20000": "dua puluh ribu rupiah",
    "5000": "lima ribu rupiah",
    "50000": "lima puluh ribu rupiah"
}

st.title("Deteksi Uang Rupiah dengan YOLOv8")
st.write("Unggah gambar uang rupiah untuk mendeteksi denominasi dan mendengarkannya.")

img_file = st.camera_input("Ambil gambar menggunakan kamera")

if img_file is not None:
    file_bytes = img_file.getvalue()
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)

    results = money_model(img, conf=0.5)
    
    terdeteksi = False

    if len(results[0].boxes) > 0:
        box = results[0].boxes[0]
        cls_id = int(box.cls[0])
        label_yolo = money_model.names[cls_id]
        # conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        st.image(img, channels="BGR", caption=f"Gambar dengan Deteksi Uang Rupiah:{label_yolo}")

        nama_uang = kamus_uang.get(label_yolo, "denominasi tidak dikenal")
        kalimat = f"Terdeteksi uang {nama_uang}"

        st.success(f"Mengucapkan: **{kalimat}**")

        tts = gTTS(kalimat, lang='id')

        sound_file = io.BytesIO()
        tts.write_to_fp(sound_file)

        st.audio(sound_file.getvalue(), format='audio/mp3', start_time=0)
    else:
        st.write("Tidak ada uang rupiah yang terdeteksi.")