# Prediksi Kalori Terbakar

Aplikasi web (Streamlit) untuk memprediksi kalori yang terbakar saat sesi latihan
berdasarkan data anggota gym, menggunakan regresi linear berganda.

## Cara menjalankan
pip install -r requirements.txt
streamlit run kalori_app.py

## Model
- Algoritma: Regresi Linear Berganda (pipeline StandardScaler + OneHotEncoder + LinearRegression)
- Dataset: Gym Members Exercise Dataset (Kaggle), 973 data
- Target: Calories_Burned
- Fitur: Age, Gender, Weight_kg, Session_Duration, Avg_BPM, Workout_Type, Experience_Level
- Evaluasi data uji (80:20, random_state=42): MAE (isi), RMSE (isi), R² (isi)
- Versi library: Python (isi), scikit-learn (isi), pandas (isi), joblib (isi)

## Aplikasi online
https://(subdomain-anda).streamlit.app