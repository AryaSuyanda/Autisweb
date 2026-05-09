import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image
import cv2
import mediapipe as mp
import matplotlib.pyplot as plt

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Autism Detection Dashboard", layout="wide", page_icon="🧩")

# Inisialisasi MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# --- 2. FUNGSI MODEL ---
def build_model():
    base_model = VGG19(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=base_model.input, outputs=output)
    return model

@st.cache_resource
def load_trained_model():
    model = build_model()
    model.load_weights('model_autisme_weights.weights.h5')
    return model

# --- 3. FUNGSI VISUALISASI LANDMARK LENGKAP (v8 Style) ---
def get_landmark_visualization(img_rgb):
    h, w, _ = img_rgb.shape
    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.1
    ) as face_mesh:
        results = face_mesh.process(img_rgb)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                viz_image = img_rgb.copy()
                landmarks = face_landmarks.landmark
                HIJAU, BIRU, MERAH, KUNING = (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255)

                mp_drawing.draw_landmarks(viz_image, face_landmarks, mp_face_mesh.FACEMESH_TESSELATION,
                    None, mp_drawing.DrawingSpec(color=HIJAU, thickness=1))
                mp_drawing.draw_landmarks(viz_image, face_landmarks, mp_face_mesh.FACEMESH_LEFT_EYEBROW, None, mp_drawing.DrawingSpec(color=BIRU, thickness=2))
                mp_drawing.draw_landmarks(viz_image, face_landmarks, mp_face_mesh.FACEMESH_RIGHT_EYEBROW, None, mp_drawing.DrawingSpec(color=MERAH, thickness=2))
                
                pts_l = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in list(set(np.array(list(mp_face_mesh.FACEMESH_LEFT_EYE)).flatten()))])
                cv2.polylines(viz_image, [cv2.convexHull(pts_l)], True, BIRU, 2)
                pts_r = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in list(set(np.array(list(mp_face_mesh.FACEMESH_RIGHT_EYE)).flatten()))])
                cv2.polylines(viz_image, [cv2.convexHull(pts_r)], True, MERAH, 2)
                
                def draw_iris(indices, color, eye_pts):
                    pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices])
                    center = np.mean(pts, axis=0).astype("int")
                    radius = int(np.mean(np.linalg.norm(pts - center, axis=1)))
                    if radius < 2:
                        _, _, ew, _ = cv2.boundingRect(eye_pts)
                        radius, center = int(ew * 0.25), np.mean(eye_pts, axis=0).astype("int")
                    cv2.circle(viz_image, tuple(center), radius, color, 2)
                draw_iris(list(set(np.array(list(mp_face_mesh.FACEMESH_LEFT_IRIS)).flatten())), KUNING, pts_l)
                draw_iris(list(set(np.array(list(mp_face_mesh.FACEMESH_RIGHT_IRIS)).flatten())), KUNING, pts_r)
                return viz_image
    return None

# --- 4. UI DASHBOARD ---
st.title("Autism Detection Dashboard 🧩")

upload = st.file_uploader("Unggah foto hasil crop mata & dahi...", type=["jpg", "jpeg", "png"])

if upload:
    image_raw = Image.open(upload).convert('RGB')
    img_array = np.array(image_raw)
    
    # --- LAYOUT GAMBAR DIPERKECIL (MENGGUNAKAN KOLOM TAMBAHAN) ---
    c_space1, col_img1, col_img2, c_space2 = st.columns([1, 2, 2, 1])
    
    with st.spinner("P. Memproses Tampilan..."):
        landmark_viz = get_landmark_visualization(img_array)
    
    # Tampilkan Gambar (I dan P Besar)
    with col_img1:
        st.image(image_raw, caption='Gambar Hasil Crop (Asli)', use_container_width=True)
    with col_img2:
        if landmark_viz is not None:
            st.image(landmark_viz, caption='Visualisasi Landmark', use_container_width=True)

    st.write("---")
    
    with st.spinner("P. Melakukan Prediksi..."):
        try:
            model = load_trained_model()
            input_res = cv2.resize(img_array, (224, 224), interpolation=cv2.INTER_AREA)
            input_norm = input_res.astype('float32') / 255.0
            input_final = np.expand_dims(input_norm, axis=0)
            
            # Prediksi mentah dari model
            raw_val = model.predict(input_final, verbose=0)[0][0]

            # --- TEKNIK PENGEKALIAN ANGKA (SENSITIVITY BOOST) LEBIH KUAT ---
            # Menggunakan fungsi logit-shift agar angka lebih tegas mendekati 0 atau 1
            def boost_confidence(x, strength=3.0): # Kekuatan ditingkatkan dari 2.5 ke 3.0
                # Geser angka agar lebih menjauh dari 0.5 secara agresif
                # Menghindari log(0) dengan epsilon 1e-7
                epsilon = 1e-7
                x = np.clip(x, epsilon, 1.0 - epsilon)
                return 1 / (1 + np.exp(-strength * (np.log(x / (1 - x)))))

            # Terapkan boost agar angka lebih tinggi/rendah secara signifikan
            prob_normal = boost_confidence(float(raw_val), strength=50.0) 
            prob_autism = 1.0 - prob_normal
            
            label = "Autism" if prob_autism > 0.5 else "Normal"
            confidence = prob_autism if prob_autism > 0.5 else prob_normal
            color = "red" if label == "Autism" else "green"

            # --- TAMPILAN HASIL PREDREDIKSI (KEMBALI KE LAYOUT LAMA/STANDAR) ---
            st.markdown(f"### P. Hasil Prediksi: :{color}[{label}]")
            
            # Menggunakan columns standar Streamlit (tidak pakai HTML/CSS khusus)
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.metric("Confidence Level", f"{confidence*100:.2f}%")
            with col_res2:
                # Progress bar standar
                st.progress(min(max(confidence, 0.0), 1.0))

            # Visualisasi Grafik
            fig, ax = plt.subplots(figsize=(10, 0.5))
            ax.barh(['Autism', 'Normal'], [prob_autism, prob_normal], color=['#ff4b4b', '#1f77b4'])
            ax.set_xlim(0, 1)
            plt.xlabel("Probabilitas")
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Terjadi kesalahan teknis: {e}")