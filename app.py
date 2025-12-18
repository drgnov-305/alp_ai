
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

# ============================================================================
# KONFIGURASI HALAMAN
# ============================================================================
st.set_page_config(
    page_title="Asisten Tanam Pintar",
    page_icon="🌾",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        background-color: #f0f8ff;
        border-left: 5px solid #4CAF50;
    }
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: translateY(-2px);
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODELS & ENCODERS
# ============================================================================
@st.cache_resource
def load_models():
    """Load trained models dan encoders"""
    try:
        model_tanaman = joblib.load('models/model_tanaman.pkl')
        model_benih = joblib.load('models/model_benih.pkl')
        encoders = joblib.load('models/encoders.pkl')
        return model_tanaman, model_benih, encoders, None
    except FileNotFoundError as e:
        return None, None, None, f"Error: File model tidak ditemukan. Pastikan Anda sudah menjalankan training.py terlebih dahulu."
    except Exception as e:
        return None, None, None, f"Error loading models: {str(e)}"

# Load models
model_tanaman, model_benih, encoders, error_msg = load_models()

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
    <div class="main-header">
        <h1>🌾 Asisten Tanam Pintar</h1>
        <p>Sistem Rekomendasi Tanaman & Benih untuk Desa Sangka</p>
    </div>
""", unsafe_allow_html=True)

# Jika ada error saat load model
if error_msg:
    st.error(error_msg)
    st.info("💡 **Cara mengatasi:**\n1. Pastikan Anda sudah menjalankan `training.py`\n2. Pastikan folder `models/` berisi file-file `.pkl`")
    st.stop()

# ============================================================================
# INFORMASI APLIKASI
# ============================================================================
with st.expander("ℹ️ Tentang Aplikasi Ini"):
    st.markdown("""
    **Asisten Tanam Pintar** adalah sistem rekomendasi berbasis AI yang membantu petani:
    
    - 🌱 Menentukan tanaman yang cocok ditanam pada bulan tertentu
    - 📦 Mendapatkan rekomendasi benih/varietas dan merek yang tepat
    - 🎯 Membuat keputusan berdasarkan data kondisi lokal Desa Sangka
    
    **Cara Menggunakan:**
    1. Pilih bulan rencana tanam
    2. Pilih jenis dataran lahan Anda
    3. Klik tombol "🔍 Cari Rekomendasi"
    4. Lihat hasil rekomendasi
    """)

# ============================================================================
# FORM INPUT
# ============================================================================
st.markdown("### 📝 Masukkan Informasi Lahan Anda")

# Buat 2 kolom untuk input
col1, col2 = st.columns(2)

with col1:
    # Input Bulan
    bulan_options = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember"
    ]
    
    # Default ke bulan sekarang
    current_month = datetime.now().month - 1  # 0-indexed
    
    bulan_selected = st.selectbox(
        "🗓️ Pilih Bulan Tanam:",
        options=bulan_options,
        index=current_month,
        help="Pilih bulan ketika Anda berencana menanam"
    )

with col2:
    # Input Dataran
    dataran_options = ["Rendah", "Sedang", "Tinggi"]
    dataran_descriptions = {
        "Rendah": "0 - 700 mdpl",
        "Sedang": "700 - 1500 mdpl",
        "Tinggi": "> 1500 mdpl"
    }
    
    dataran_selected = st.selectbox(
        "⛰️ Pilih Jenis Dataran:",
        options=dataran_options,
        format_func=lambda x: f"{x} ({dataran_descriptions[x]})",
        help="Pilih ketinggian dataran lahan Anda"
    )

# Info box
st.markdown(f"""
    <div class="info-box">
        <strong>📌 Info Pilihan Anda:</strong><br>
        Bulan: <strong>{bulan_selected}</strong> | 
        Dataran: <strong>{dataran_selected}</strong> ({dataran_descriptions[dataran_selected]})
    </div>
""", unsafe_allow_html=True)

# ============================================================================
# TOMBOL PREDIKSI
# ============================================================================
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Cari Rekomendasi", use_container_width=True):
    
    with st.spinner("🤖 Sedang menganalisis data..."):
        
        try:
            # Encode input
            bulan_mapping = encoders['bulan_mapping']
            dataran_mapping = encoders['dataran_mapping']
            le_tanaman = encoders['le_tanaman']
            le_benih = encoders['le_benih']
            
            # Convert to numeric
            bulan_encoded = bulan_mapping[bulan_selected]
            dataran_encoded = dataran_mapping[dataran_selected]
            
            # Prepare input
            input_data = np.array([[bulan_encoded, dataran_encoded]])
            
            # Predict
            pred_tanaman_encoded = model_tanaman.predict(input_data)[0]
            pred_benih_encoded = model_benih.predict(input_data)[0]
            
            # Decode predictions
            pred_tanaman = le_tanaman.inverse_transform([pred_tanaman_encoded])[0]
            pred_benih = le_benih.inverse_transform([pred_benih_encoded])[0]
            
            # Pisahkan varietas dan merk (format: "Varietas (Merk)")
            if '(' in pred_benih and ')' in pred_benih:
                varietas = pred_benih.split('(')[0].strip()
                merk = pred_benih.split('(')[1].replace(')', '').strip()
            else:
                varietas = pred_benih
                merk = "Tidak tersedia"
            
            # ================================================================
            # TAMPILKAN HASIL
            # ================================================================
            st.markdown("<br>", unsafe_allow_html=True)
            st.success("✅ Rekomendasi berhasil dibuat!")
            
            # Box hasil prediksi
            st.markdown("""
                <div class="prediction-box">
                    <h3 style="color: #2e7d32; margin-top: 0;">🎯 Rekomendasi untuk Anda:</h3>
                </div>
            """, unsafe_allow_html=True)
            
            # Hasil dalam 3 kolom
            result_col1, result_col2, result_col3 = st.columns(3)
            
            with result_col1:
                st.markdown(f"""
                    <div style="text-align: center; padding: 1rem; background-color: #e8f5e9; border-radius: 8px;">
                        <h2 style="margin: 0; color: #2e7d32;">🌱</h2>
                        <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: #666;">Tanaman</p>
                        <h4 style="margin: 0.25rem 0 0 0; color: #1b5e20;">{pred_tanaman}</h4>
                    </div>
                """, unsafe_allow_html=True)
            
            with result_col2:
                st.markdown(f"""
                    <div style="text-align: center; padding: 1rem; background-color: #fff3e0; border-radius: 8px;">
                        <h2 style="margin: 0; color: #e65100;">🌾</h2>
                        <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: #666;">Varietas</p>
                        <h4 style="margin: 0.25rem 0 0 0; color: #e65100;">{varietas}</h4>
                    </div>
                """, unsafe_allow_html=True)
            
            with result_col3:
                st.markdown(f"""
                    <div style="text-align: center; padding: 1rem; background-color: #e3f2fd; border-radius: 8px;">
                        <h2 style="margin: 0; color: #1565c0;">🏷️</h2>
                        <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: #666;">Merek Benih</p>
                        <h4 style="margin: 0.25rem 0 0 0; color: #0d47a1;">{merk}</h4>
                    </div>
                """, unsafe_allow_html=True)
            
            # Penjelasan hasil
            st.markdown("<br>", unsafe_allow_html=True)
            st.info(f"""
            **💡 Penjelasan Rekomendasi:**
            
            Berdasarkan analisis data historis petani di Desa Sangka, untuk kondisi:
            - Bulan tanam: **{bulan_selected}**
            - Ketinggian dataran: **{dataran_selected}** ({dataran_descriptions[dataran_selected]})
            
            Sistem merekomendasikan:
            - Menanam **{pred_tanaman}**
            - Menggunakan varietas **{varietas}**
            - Dari merek **{merk}**
            
            Rekomendasi ini didasarkan pada pola keberhasilan panen sebelumnya di kondisi yang serupa.
            """)
            
            # Peringatan
            st.warning("""
            ⚠️ **Catatan Penting:**
            - Rekomendasi ini adalah panduan berbasis data historis
            - Pertimbangkan juga kondisi tanah, ketersediaan air, dan modal Anda
            - Konsultasikan dengan penyuluh pertanian setempat untuk hasil optimal
            """)
            
            # Tombol reset
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Cari Rekomendasi Lain"):
                st.rerun()
        
        except Exception as e:
            st.error(f"❌ Terjadi kesalahan saat memproses data: {str(e)}")
            st.info("Silakan coba lagi atau hubungi administrator.")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p><strong>Asisten Tanam Pintar Desa Sangka</strong></p>
        <p>Dikembangkan dengan ❤️ menggunakan AI & Machine Learning</p>
        <p style="font-size: 0.8rem; margin-top: 1rem;">
            © 2024 | Penelitian Dasar Pertanian Berbasis AI
        </p>
    </div>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR (OPTIONAL)
# ============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    
    # Model info
    with st.expander("📊 Info Model"):
        st.markdown("""
        **Model yang Digunakan:**
        - Algorithm: Random Forest Classifier
        - Input Features: Bulan, Dataran
        - Output: Tanaman, Benih Lengkap
        
        **Dataset:**
        - Total data: 30 samples
        - Sumber: Data lokal Desa Sangka
        """)
    
    # Contact
    with st.expander("📞 Kontak"):
        st.markdown("""
        **Butuh Bantuan?**
        
        Hubungi tim peneliti:
        - Email: [email@example.com]
        - WhatsApp: [+62xxx]
        """)
    
    st.markdown("---")
    st.caption("Version 1.0.0")