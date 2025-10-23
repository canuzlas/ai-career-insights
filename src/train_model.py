"""
Model Eğitimi ve Değerlendirme Modülü
-------------------------------------
Bu modül, farklı ML modellerini eğitir ve performanslarını karşılaştırır.

Modeller:
- Linear Regression (Baseline)
- Random Forest Regressor
- XGBoost Regressor
- CatBoost Regressor
- Ridge & Lasso Regression
"""

import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost yüklü değil. 'pip install xgboost' ile yükleyebilirsiniz.")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("⚠️  CatBoost yüklü değil. 'pip install catboost' ile yükleyebilirsiniz.")

import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class SalaryPredictor:
    """
    Maaş tahmini için model eğitimi ve değerlendirme sınıfı.
    """
    
    def __init__(self, random_state=42):
        """
        Args:
            random_state (int): Reproducibility için seed
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def prepare_features(self, df, target_col='salary_in_usd'):
        """
        Özellikleri hazırlar ve train/test split yapar.
        
        Args:
            df (pd.DataFrame): Özellikler içeren veri
            target_col (str): Hedef değişken
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        print("\n📊 Özellikler Hazırlanıyor...")
        
        # Hedef değişkeni ayır
        y = df[target_col]
        
        # Kullanılmayacak sütunları belirle
        exclude_cols = [
            target_col,
            'job_title', 'job_title_cleaned', 'job_title_processed',
            'job_keywords',  # List tipinde, doğrudan kullanılamaz
            'employee_residence', 'company_location',  # Categorical, encode edilmiş versiyonları kullanılacak
            'experience_level', 'employment_type', 'company_size',  # Encode edilmiş versiyonları kullanılacak
            'seniority_level',  # Categorical, encoded versiyonu kullanılacak
            'Unnamed: 0', 'salary', 'salary_in_usd'  # Index ve hedef değişken
        ]
        
        # Sadece numerik sütunları al
        X = df.select_dtypes(include=[np.number]).copy()
        
        # Exclude edilen sütunları çıkar
        cols_to_exclude = [col for col in exclude_cols if col in X.columns]
        X = X.drop(columns=cols_to_exclude, errors='ignore')
        
        # Unnamed kolonları çıkar
        X = X.loc[:, ~X.columns.str.contains('^Unnamed')]
        
        self.feature_names = X.columns.tolist()
        
        print(f"   ✓ Feature sayısı: {X.shape[1]}")
        print(f"   ✓ Örnek sayısı: {X.shape[0]}")
        print(f"   • İlk 10 feature: {self.feature_names[:10]}")
        
        # Train/Test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )
        
        print(f"\n✂️  Train/Test Split:")
        print(f"   • Train: {X_train.shape[0]} samples")
        print(f"   • Test: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def train_linear_regression(self, X_train, y_train):
        """Linear Regression (Baseline) eğitir."""
        print("\n🔵 Linear Regression eğitiliyor...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        self.models['Linear Regression'] = model
        print("   ✓ Eğitim tamamlandı")
        return model
    
    def train_ridge(self, X_train, y_train, alpha=1.0):
        """Ridge Regression eğitir."""
        print("\n🔵 Ridge Regression eğitiliyor...")
        model = Ridge(alpha=alpha, random_state=self.random_state)
        model.fit(X_train, y_train)
        self.models['Ridge'] = model
        print(f"   ✓ Eğitim tamamlandı (alpha={alpha})")
        return model
    
    def train_lasso(self, X_train, y_train, alpha=1.0):
        """Lasso Regression eğitir."""
        print("\n🔵 Lasso Regression eğitiliyor...")
        model = Lasso(alpha=alpha, random_state=self.random_state)
        model.fit(X_train, y_train)
        self.models['Lasso'] = model
        print(f"   ✓ Eğitim tamamlandı (alpha={alpha})")
        return model
    
    def train_random_forest(self, X_train, y_train, n_estimators=100):
        """Random Forest Regressor eğitir."""
        print("\n🌲 Random Forest eğitiliyor...")
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            random_state=self.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        print(f"   ✓ Eğitim tamamlandı ({n_estimators} trees)")
        return model
    
    def train_xgboost(self, X_train, y_train):
        """XGBoost Regressor eğitir."""
        if not XGBOOST_AVAILABLE:
            print("\n⚠️  XGBoost kullanılamıyor, atlanıyor...")
            return None
        
        print("\n🚀 XGBoost eğitiliyor...")
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=7,
            random_state=self.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        print("   ✓ Eğitim tamamlandı")
        return model
    
    def train_catboost(self, X_train, y_train):
        """CatBoost Regressor eğitir."""
        if not CATBOOST_AVAILABLE:
            print("\n⚠️  CatBoost kullanılamıyor, atlanıyor...")
            return None
        
        print("\n🐱 CatBoost eğitiliyor...")
        model = CatBoostRegressor(
            iterations=100,
            learning_rate=0.1,
            depth=7,
            random_state=self.random_state,
            verbose=False
        )
        model.fit(X_train, y_train)
        self.models['CatBoost'] = model
        print("   ✓ Eğitim tamamlandı")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Model performansını değerlendirir.
        
        Returns:
            dict: Metrikler
        """
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        self.results[model_name] = metrics
        
        print(f"\n📈 {model_name} Performansı:")
        print(f"   • R² Score: {r2:.4f}")
        print(f"   • MAE: ${mae:,.0f}")
        print(f"   • RMSE: ${rmse:,.0f}")
        print(f"   • MAPE: {mape:.2f}%")
        
        return metrics
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Tüm modelleri eğitir ve değerlendirir."""
        print("\n" + "="*60)
        print("🎯 TÜM MODELLER EĞİTİLİYOR")
        print("="*60)
        
        # Linear Regression
        model = self.train_linear_regression(X_train, y_train)
        self.evaluate_model(model, X_test, y_test, 'Linear Regression')
        
        # Ridge
        model = self.train_ridge(X_train, y_train)
        self.evaluate_model(model, X_test, y_test, 'Ridge')
        
        # Lasso
        model = self.train_lasso(X_train, y_train)
        self.evaluate_model(model, X_test, y_test, 'Lasso')
        
        # Random Forest
        model = self.train_random_forest(X_train, y_train)
        self.evaluate_model(model, X_test, y_test, 'Random Forest')
        
        # XGBoost
        model = self.train_xgboost(X_train, y_train)
        if model:
            self.evaluate_model(model, X_test, y_test, 'XGBoost')
        
        # CatBoost
        model = self.train_catboost(X_train, y_train)
        if model:
            self.evaluate_model(model, X_test, y_test, 'CatBoost')
        
        # En iyi modeli belirle
        self.select_best_model()
        
        print("\n" + "="*60)
        print("✅ TÜM MODELLER EĞİTİLDİ VE DEĞERLENDİRİLDİ!")
        print("="*60)
    
    def select_best_model(self):
        """En iyi modeli seçer (R² skoruna göre)."""
        best_r2 = -np.inf
        
        for model_name, metrics in self.results.items():
            if metrics['R2'] > best_r2:
                best_r2 = metrics['R2']
                self.best_model_name = model_name
                self.best_model = self.models[model_name]
        
        print(f"\n🏆 En İyi Model: {self.best_model_name}")
        print(f"   • R² Score: {self.results[self.best_model_name]['R2']:.4f}")
    
    def plot_results(self, save_path='models/model_comparison.png'):
        """Model karşılaştırma grafiği çizer."""
        print("\n📊 Sonuçlar görselleştiriliyor...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performans Karşılaştırması', fontsize=16, fontweight='bold')
        
        models = list(self.results.keys())
        
        # R² Score
        r2_scores = [self.results[m]['R2'] for m in models]
        axes[0, 0].barh(models, r2_scores, color='skyblue')
        axes[0, 0].set_xlabel('R² Score')
        axes[0, 0].set_title('R² Score (Yüksek = İyi)')
        axes[0, 0].axvline(x=0.8, color='red', linestyle='--', alpha=0.5)
        
        # MAE
        mae_scores = [self.results[m]['MAE'] for m in models]
        axes[0, 1].barh(models, mae_scores, color='lightcoral')
        axes[0, 1].set_xlabel('Mean Absolute Error ($)')
        axes[0, 1].set_title('MAE (Düşük = İyi)')
        
        # RMSE
        rmse_scores = [self.results[m]['RMSE'] for m in models]
        axes[1, 0].barh(models, rmse_scores, color='lightgreen')
        axes[1, 0].set_xlabel('Root Mean Squared Error ($)')
        axes[1, 0].set_title('RMSE (Düşük = İyi)')
        
        # MAPE
        mape_scores = [self.results[m]['MAPE'] for m in models]
        axes[1, 1].barh(models, mape_scores, color='lightyellow')
        axes[1, 1].set_xlabel('Mean Absolute Percentage Error (%)')
        axes[1, 1].set_title('MAPE (Düşük = İyi)')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Grafik kaydedildi: {save_path}")
        plt.close()
    
    def save_model(self, model_path='models/best_salary_predictor.pkl'):
        """En iyi modeli ve metadata'yı kaydeder."""
        print(f"\n💾 Model kaydediliyor: {model_path}")
        
        # Model ve metadata paketi
        model_package = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_names': self.feature_names,
            'metrics': self.results[self.best_model_name],
            'all_results': self.results
        }
        
        joblib.dump(model_package, model_path)
        
        # Sonuçları JSON olarak da kaydet
        results_path = model_path.replace('.pkl', '_results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=4)
        
        print(f"   ✓ Model kaydedildi: {model_path}")
        print(f"   ✓ Sonuçlar kaydedildi: {results_path}")


def main():
    """Ana eğitim pipeline'ı."""
    print("="*70)
    print("🚀 SALARY PREDICTION MODEL TRAINING PIPELINE")
    print("="*70)
    
    # Veriyi yükle
    try:
        df = pd.read_csv('data/processed/salaries_processed.csv')
        print(f"\n✅ İşlenmiş veri yüklendi: {df.shape}")
    except FileNotFoundError:
        print("\n❌ Hata: data/processed/salaries_processed.csv bulunamadı!")
        print("💡 Önce data_preprocessing.py ve feature_engineering.py çalıştırın.")
        return
    
    # Model eğitimi
    predictor = SalaryPredictor(random_state=42)
    X_train, X_test, y_train, y_test = predictor.prepare_features(df)
    predictor.train_all_models(X_train, X_test, y_train, y_test)
    
    # Sonuçları görselleştir
    predictor.plot_results()
    
    # Modeli kaydet
    predictor.save_model()
    
    print("\n" + "="*70)
    print("✅ MODEL EĞİTİMİ TAMAMLANDI!")
    print("="*70)


if __name__ == "__main__":
    main()
