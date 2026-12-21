import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kalori Terbakar",
    page_icon="🔥",
    layout="centered"
)

MODEL_PATH = "model_kalori_pipeline.pkl"
FITUR = ["Age", "Gender", "Weight_kg", "Session_Duration",
         "Avg_BPM", "Workout_Type", "Experience_Level"]
LABEL_LEVEL = {1: "1 - Pemula", 2: "2 - Menengah", 3: "3 - Mahir"}

@st.cache_resource
def muat_model(path):
    """Memuat model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)

def kategori_kalori(hasil, q1, q3):
    """Mengelompokkan hasil prediksi berdasarkan sebaran data latih."""
    if hasil < q1:
        return "Rendah"
    elif hasil <= q3:
        return "Sedang"
    return "Tinggi"

try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

info = getattr(model, "info_", {})
rentang = info.get("rentang", {})

st.title("🔥 Prediksi Kalori Terbakar")
st.write(
    "Masukkan data anggota gym dan sesi latihan untuk memperoleh "
    "estimasi kalori yang terbakar (kkal)."
)

umur = st.number_input("Usia (tahun)", min_value=10, max_value=90, value=30, step=1)
gender = st.radio("Jenis kelamin", ["Male", "Female"], horizontal=True)
berat = st.number_input("Berat badan (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
durasi = st.number_input("Durasi sesi latihan (jam)", min_value=0.0, max_value=5.0, value=1.0, step=0.05)
bpm = st.number_input("Detak jantung rata-rata saat latihan (bpm)", min_value=40, max_value=220, value=140, step=1)
jenis = st.selectbox("Jenis latihan", ["Yoga", "HIIT", "Cardio", "Strength"])
level = st.selectbox("Tingkat pengalaman", [1, 2, 3], format_func=lambda x: LABEL_LEVEL[x])

if st.button("Prediksi Kalori"):
    nilai = {
        "Age": umur, "Gender": gender, "Weight_kg": berat,
        "Session_Duration": durasi, "Avg_BPM": bpm,
        "Workout_Type": jenis, "Experience_Level": level,
    }

    if durasi <= 0:
        st.error("Durasi sesi harus lebih dari 0 jam.")
    else:
        luar = [
            f for f, (bawah, atas) in rentang.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            detail = "; ".join(f"{f}: {rentang[f][0]}-{rentang[f][1]}" for f in luar)
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
                f"({detail}). Prediksi kurang reliable."
            )

        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0) 
            rata = info.get("rata_target")

            st.subheader("Hasil Prediksi")
            if rata:
                st.metric("Prediksi kalori terbakar", f"{hasil:,.0f} kkal",
                          delta=f"{hasil - rata:+,.0f} kkal dari rata-rata data latih")
            else:
                st.metric("Prediksi kalori terbakar", f"{hasil:,.0f} kkal")

            if "q1" in info and "q3" in info:
                st.success(f"Kategori kalori: {kategori_kalori(hasil, info['q1'], info['q3'])}")

            if rata:
                grafik = pd.DataFrame(
                    {"Kalori (kkal)": [hasil, rata]},
                    index=["Prediksi Anda", "Rata-rata data latih"],
                )
                st.bar_chart(grafik)

with st.expander("Informasi model"):
    if info:
        st.write(f"**Algoritma:** {info.get('algoritma', '-')}")
        st.write(f"**Dataset:** {info.get('dataset', '-')} ({info.get('jumlah_data', '-')} data)")
        st.write(
            f"**Evaluasi data uji:** MAE {info.get('mae', '-')} kkal, "
            f"RMSE {info.get('rmse', '-')} kkal, R² {info.get('r2', '-')}"
        )
        st.write("**Rentang data latih:** " + "; ".join(f"{k}: {v[0]}-{v[1]}" for k, v in rentang.items()))
    else:
        st.write("Informasi model tidak tersedia pada file model ini.")

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan pengukuran kalori yang sebenarnya."
)