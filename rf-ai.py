import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" TRAINING MODEL AI - ASISTEN TANAM PINTAR DESA SANGKA")
print("="*70)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n[1/7] 📂 Loading Dataset...")

df = pd.read_csv('desa_sengka_dataset.csv')

print(f"✅ Dataset loaded successfully!")
print(f"   Total rows: {len(df)}")
print(f"   Total columns: {len(df.columns)}")

# ============================================================================
# 2. SELECT RELEVANT COLUMNS
# ============================================================================
print("\n[2/7] 🔍 Selecting Relevant Columns...")

# Fokus hanya kolom yang dibutuhkan
columns_needed = ['Tanaman', 'Bulan', 'Dataran', 'Benih/Varietas', 'Merk Benih']
df_clean = df[columns_needed].copy()

# Hapus baris yang kosong
df_clean = df_clean.dropna()

print(f"✅ Relevant columns selected")
print(f"   Cleaned data: {len(df_clean)} rows")
print(f"\n   Column info:")
print(f"   - Tanaman: {df_clean['Tanaman'].nunique()} unique types")
print(f"   - Bulan: {df_clean['Bulan'].nunique()} unique months")
print(f"   - Dataran: {df_clean['Dataran'].nunique()} unique types")
print(f"   - Benih/Varietas: {df_clean['Benih/Varietas'].nunique()} unique types")
print(f"   - Merk Benih: {df_clean['Merk Benih'].nunique()} unique brands")

# ============================================================================
# 3. CREATE COMBINED FEATURE
# ============================================================================
print("\n[3/7] 🔗 Creating Combined Benih Feature...")

# Gabungkan Varietas + Merk Benih menjadi satu kolom
df_clean['Benih_Lengkap'] = df_clean['Benih/Varietas'] + ' (' + df_clean['Merk Benih'] + ')'

print(f"✅ Combined feature created")
print(f"   Total unique combinations: {df_clean['Benih_Lengkap'].nunique()}")
print(f"\n   Sample combinations:")
for i, item in enumerate(df_clean['Benih_Lengkap'].unique()[:5], 1):
    print(f"   {i}. {item}")

# ============================================================================
# 4. ENCODE CATEGORICAL DATA
# ============================================================================
print("\n[4/7] 🔤 Encoding Categorical Data...")

# Mapping untuk Bulan
bulan_mapping = {
    'Januari': 1, 'Februari': 2, 'Maret': 3, 'April': 4,
    'Mei': 5, 'Juni': 6, 'Juli': 7, 'Agustus': 8,
    'September': 9, 'Oktober': 10, 'November': 11, 'Desember': 12,
    'Sepanjang Tahun': 0
}

df_clean['Bulan_Encoded'] = df_clean['Bulan'].map(bulan_mapping)

# Mapping untuk Dataran
dataran_mapping = {
    'Rendah': 0, 
    'Sedang': 1, 
    'Tinggi': 2, 
    'Sedang/Tinggi': 1.5
}

df_clean['Dataran_Encoded'] = df_clean['Dataran'].map(dataran_mapping)

# Label Encoders untuk output
le_tanaman = LabelEncoder()
le_benih = LabelEncoder()

df_clean['Tanaman_Encoded'] = le_tanaman.fit_transform(df_clean['Tanaman'])
df_clean['Benih_Encoded'] = le_benih.fit_transform(df_clean['Benih_Lengkap'])

print("✅ Encoding completed")
print(f"   Bulan: {df_clean['Bulan'].nunique()} categories → numeric values")
print(f"   Dataran: {df_clean['Dataran'].nunique()} categories → numeric values")
print(f"   Tanaman: {df_clean['Tanaman'].nunique()} classes")
print(f"   Benih Lengkap: {df_clean['Benih_Lengkap'].nunique()} classes")

# ============================================================================
# 5. PREPARE FEATURES AND TARGETS
# ============================================================================
print("\n[5/7] 📦 Preparing Training Data...")

# Features (Input): Bulan + Dataran
X = df_clean[['Bulan_Encoded', 'Dataran_Encoded']]

# Targets (Output)
y_tanaman = df_clean['Tanaman_Encoded']
y_benih = df_clean['Benih_Encoded']

print(f"✅ Data prepared")
print(f"   Features (X) shape: {X.shape}")
print(f"   Target 1 (Tanaman) shape: {y_tanaman.shape}")
print(f"   Target 2 (Benih) shape: {y_benih.shape}")

# ============================================================================
# 6. TRAIN-TEST SPLIT
# ============================================================================
print("\n[6/7] ✂️  Splitting Data (Train: 80%, Test: 20%)...")

# Karena dataset kecil (30 rows), kita gunakan random_state yang sama
# untuk konsistensi hasil
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Split untuk Model Tanaman
# Check if each class has at least 2 samples (required for stratification)
min_class_count_t = y_tanaman.value_counts().min() if len(y_tanaman.unique()) > 1 else float('inf')
stratify_t = y_tanaman if min_class_count_t >= 2 else None

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X, y_tanaman, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=stratify_t
)

# Split untuk Model Benih
# Check if each class has at least 2 samples (required for stratification)
min_class_count_b = y_benih.value_counts().min() if len(y_benih.unique()) > 1 else float('inf')
stratify_b = y_benih if min_class_count_b >= 2 else None

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X, y_benih, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=stratify_b
)

print(f"✅ Data split completed")
print(f"   Training samples: {len(X_train_t)}")
print(f"   Testing samples: {len(X_test_t)}")

# ============================================================================
# 7. TRAIN RANDOM FOREST MODELS
# ============================================================================
print("\n[7/7] 🤖 Training Random Forest Models...")
print("="*70)

# Hyperparameters untuk mencegah overfitting
RF_PARAMS = {
    'n_estimators': 100,        # Jumlah trees
    'max_depth': 5,             # Limit depth untuk prevent overfitting
    'min_samples_split': 3,     # Min samples untuk split node
    'min_samples_leaf': 2,      # Min samples di leaf node
    'random_state': RANDOM_STATE,
    'max_features': 'sqrt'      # Limit features per split
}

# ─────────────────────────────────────────────────────────────────────────
# MODEL 1: PREDIKSI TANAMAN
# ─────────────────────────────────────────────────────────────────────────
print("\n📊 MODEL 1: PREDIKSI TANAMAN")
print("-" * 70)

model_tanaman = RandomForestClassifier(**RF_PARAMS)
model_tanaman.fit(X_train_t, y_train_t)

# Prediksi
y_pred_train_t = model_tanaman.predict(X_train_t)
y_pred_test_t = model_tanaman.predict(X_test_t)

# Evaluasi
train_acc_t = accuracy_score(y_train_t, y_pred_train_t)
test_acc_t = accuracy_score(y_test_t, y_pred_test_t)

print(f"Training Accuracy:   {train_acc_t*100:.2f}%")
print(f"Test Accuracy:       {test_acc_t*100:.2f}%")
print(f"Overfitting Gap:     {(train_acc_t - test_acc_t)*100:.2f}%")

if train_acc_t - test_acc_t > 0.15:
    print("⚠️  Warning: Possible overfitting (gap > 15%)")
elif train_acc_t - test_acc_t < 0.05:
    print("✅ Excellent: Minimal overfitting")
else:
    print("✅ Good: Acceptable overfitting level")

# Feature Importance
print("\nFeature Importance:")
for idx, importance in enumerate(model_tanaman.feature_importances_):
    feature_name = ['Bulan', 'Dataran'][idx]
    print(f"  {feature_name}: {importance*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────
# MODEL 2: PREDIKSI BENIH LENGKAP (Varietas + Merk)
# ─────────────────────────────────────────────────────────────────────────
print("\n📊 MODEL 2: PREDIKSI BENIH LENGKAP")
print("-" * 70)

model_benih = RandomForestClassifier(**RF_PARAMS)
model_benih.fit(X_train_b, y_train_b)

# Prediksi
y_pred_train_b = model_benih.predict(X_train_b)
y_pred_test_b = model_benih.predict(X_test_b)

# Evaluasi
train_acc_b = accuracy_score(y_train_b, y_pred_train_b)
test_acc_b = accuracy_score(y_test_b, y_pred_test_b)

print(f"Training Accuracy:   {train_acc_b*100:.2f}%")
print(f"Test Accuracy:       {test_acc_b*100:.2f}%")
print(f"Overfitting Gap:     {(train_acc_b - test_acc_b)*100:.2f}%")

if train_acc_b - test_acc_b > 0.15:
    print("⚠️  Warning: Possible overfitting (gap > 15%)")
elif train_acc_b - test_acc_b < 0.05:
    print("✅ Excellent: Minimal overfitting")
else:
    print("✅ Good: Acceptable overfitting level")

# Feature Importance
print("\nFeature Importance:")
for idx, importance in enumerate(model_benih.feature_importances_):
    feature_name = ['Bulan', 'Dataran'][idx]
    print(f"  {feature_name}: {importance*100:.1f}%")

# ============================================================================
# 8. RETRAIN ON FULL DATASET FOR PRODUCTION
# ============================================================================
print("\n" + "="*70)
print("🔄 Retraining on Full Dataset for Production Deployment...")
print("="*70)

# Retrain dengan semua data untuk deployment
model_tanaman_full = RandomForestClassifier(**RF_PARAMS)
model_tanaman_full.fit(X, y_tanaman)

model_benih_full = RandomForestClassifier(**RF_PARAMS)
model_benih_full.fit(X, y_benih)

print("✅ Production models trained on full dataset")

# ============================================================================
# 9. SAVE MODELS & ENCODERS
# ============================================================================
print("\n💾 Saving Models and Encoders...")

# Save models
joblib.dump(model_tanaman_full, 'models/model_tanaman.pkl')
joblib.dump(model_benih_full, 'models/model_benih.pkl')

# Save encoders dan mappings
encoders = {
    'le_tanaman': le_tanaman,
    'le_benih': le_benih,
    'bulan_mapping': bulan_mapping,
    'dataran_mapping': dataran_mapping
}
joblib.dump(encoders, 'models/encoders.pkl')

print("✅ Files saved:")
print("   - models/model_tanaman.pkl")
print("   - models/model_benih.pkl")
print("   - models/encoders.pkl")

# ============================================================================
# 10. TEST PREDICTION
# ============================================================================
print("\n" + "="*70)
print("🧪 TESTING PREDICTION")
print("="*70)

# Test case: Oktober + Rendah
test_bulan = 10  # Oktober
test_dataran = 0  # Rendah

print(f"\nInput:")
print(f"  🗓️  Bulan: Oktober")
print(f"  ⛰️  Dataran: Rendah")

# Predict
pred_tanaman_encoded = model_tanaman_full.predict([[test_bulan, test_dataran]])[0]
pred_benih_encoded = model_benih_full.predict([[test_bulan, test_dataran]])[0]

# Decode
pred_tanaman = le_tanaman.inverse_transform([pred_tanaman_encoded])[0]
pred_benih = le_benih.inverse_transform([pred_benih_encoded])[0]

print(f"\nPrediksi:")
print(f"  🌱 Tanaman: {pred_tanaman}")
print(f"  📦 Benih Lengkap: {pred_benih}")

# ============================================================================
# 11. FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("📋 TRAINING SUMMARY")
print("="*70)
print(f"Dataset Size: {len(df_clean)} samples")
print(f"Train-Test Split: {int((1-TEST_SIZE)*100)}% - {int(TEST_SIZE*100)}%")
print(f"Random Forest Parameters:")
print(f"  - n_estimators: {RF_PARAMS['n_estimators']}")
print(f"  - max_depth: {RF_PARAMS['max_depth']}")
print(f"  - min_samples_split: {RF_PARAMS['min_samples_split']}")
print(f"  - min_samples_leaf: {RF_PARAMS['min_samples_leaf']}")

print(f"\n🎯 MODEL PERFORMANCE")
print("-" * 70)
print(f"Model Tanaman:")
print(f"  Training Accuracy:  {train_acc_t*100:.2f}%")
print(f"  Test Accuracy:      {test_acc_t*100:.2f}%")
print(f"  Overfitting Gap:    {(train_acc_t - test_acc_t)*100:.2f}%")

print(f"\nModel Benih Lengkap:")
print(f"  Training Accuracy:  {train_acc_b*100:.2f}%")
print(f"  Test Accuracy:      {test_acc_b*100:.2f}%")
print(f"  Overfitting Gap:    {(train_acc_b - test_acc_b)*100:.2f}%")

print("\n" + "="*70)
print("✨ TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)
print("\n🚀 Next Steps:")
print("   1. Review model performance metrics above")
print("   2. If satisfied, proceed to run app.py")
print("   3. Test the Streamlit interface with different inputs")
print("   4. Collect feedback from stakeholders/petani")
print("\n" + "="*70)