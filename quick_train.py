"""
Hızlı Model Eğitimi - Sadece temel feature'larla
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

print("="*60)
print("🚀 BASIT MODEL EĞİTİMİ")
print("="*60)

# Veriyi yükle
try:
    df = pd.read_csv('data/processed/salaries_processed.csv')
    print(f"✅ Veri yüklendi: {df.shape}")
except:
    df = pd.read_csv('data/raw/salaries.csv')
    print(f"✅ Ham veri yüklendi: {df.shape}")

# Hedef değişken
y = df['salary_in_usd']

# Basit feature'lar seç
feature_cols = []

# work_year
if 'work_year' in df.columns:
    feature_cols.append('work_year')

# experience_level - encode et
if 'experience_level' in df.columns:
    exp_map = {'EN': 1, 'MI': 2, 'SE': 3, 'EX': 4}
    df['exp_encoded'] = df['experience_level'].map(exp_map)
    feature_cols.append('exp_encoded')

# employment_type - FT için dummy
if 'employment_type' in df.columns:
    df['is_fulltime'] = (df['employment_type'] == 'FT').astype(int)
    feature_cols.append('is_fulltime')

# remote_ratio
if 'remote_ratio' in df.columns:
    feature_cols.append('remote_ratio')
    df['is_remote'] = (df['remote_ratio'] == 100).astype(int)
    df['is_hybrid'] = (df['remote_ratio'] == 50).astype(int)
    feature_cols.extend(['is_remote', 'is_hybrid'])

# company_size - encode et
if 'company_size' in df.columns:
    size_map = {'S': 1, 'M': 2, 'L': 3}
    df['size_encoded'] = df['company_size'].map(size_map)
    feature_cols.append('size_encoded')

# company_location - high salary countries
if 'company_location' in df.columns:
    high_salary = ['US', 'CA', 'GB', 'DE', 'CH', 'AU', 'IL', 'NL', 'SE']
    df['is_high_salary_country'] = df['company_location'].isin(high_salary).astype(int)
    feature_cols.append('is_high_salary_country')

X = df[feature_cols].fillna(0)

print(f"\n📊 Features: {len(feature_cols)}")
print(f"   {feature_cols}")
print(f"\n💰 Maaş range: ${y.min():,.0f} - ${y.max():,.0f}")
print(f"   Ortalama: ${y.mean():,.0f}")

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✂️  Split: {len(X_train)} train, {len(X_test)} test")

# Ridge model (regularized, daha stable)
print("\n🔵 Ridge Regression eğitiliyor...")
ridge = Ridge(alpha=10.0, random_state=42)
ridge.fit(X_train, y_train)

y_pred_train = ridge.predict(X_train)
y_pred_test = ridge.predict(X_test)

train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)

print(f"   Train R²: {train_r2:.3f}")
print(f"   Test R²: {test_r2:.3f}")
print(f"   Test MAE: ${test_mae:,.0f}")

# Random Forest
print("\n🌲 Random Forest eğitiliyor...")
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred_train_rf = rf.predict(X_train)
y_pred_test_rf = rf.predict(X_test)

train_r2_rf = r2_score(y_train, y_pred_train_rf)
test_r2_rf = r2_score(y_test, y_pred_test_rf)
test_mae_rf = mean_absolute_error(y_test, y_pred_test_rf)

print(f"   Train R²: {train_r2_rf:.3f}")
print(f"   Test R²: {test_r2_rf:.3f}")
print(f"   Test MAE: ${test_mae_rf:,.0f}")

# En iyi modeli seç
if test_r2_rf > test_r2:
    best_model = rf
    best_name = 'Random Forest'
    best_metrics = {
        'R2': test_r2_rf,
        'MAE': test_mae_rf,
        'RMSE': np.sqrt(np.mean((y_test - y_pred_test_rf)**2))
    }
else:
    best_model = ridge
    best_name = 'Ridge'
    best_metrics = {
        'R2': test_r2,
        'MAE': test_mae,
        'RMSE': np.sqrt(np.mean((y_test - y_pred_test)**2))
    }

print(f"\n🏆 En iyi model: {best_name}")
print(f"   R² Score: {best_metrics['R2']:.4f}")
print(f"   MAE: ${best_metrics['MAE']:,.0f}")

# Model paketi
model_package = {
    'model': best_model,
    'model_name': best_name,
    'feature_names': feature_cols,
    'metrics': best_metrics
}

# Kaydet
joblib.dump(model_package, 'models/best_salary_predictor.pkl')
print(f"\n💾 Model kaydedildi: models/best_salary_predictor.pkl")

# Test tahmini
print("\n🧪 Test Tahmini:")
test_input = X_test.iloc[0:1]
prediction = best_model.predict(test_input)[0]
actual = y_test.iloc[0]
print(f"   Tahmin: ${prediction:,.0f}")
print(f"   Gerçek: ${actual:,.0f}")
print(f"   Fark: ${abs(prediction - actual):,.0f}")

print("\n" + "="*60)
print("✅ EĞİTİM TAMAMLANDI!")
print("="*60)
