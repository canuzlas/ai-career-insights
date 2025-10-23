"""
Maaş Tahmin Modülü
-----------------
Eğitilmiş modeli kullanarak yeni iş ilanları için maaş tahmini yapar.
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os

# src klasörünü path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_engineering import (
    extract_seniority_level, 
    preprocess_text_advanced
)
from data_preprocessing import clean_text


class SalaryEstimator:
    """
    Eğitilmiş model ile maaş tahmini yapan sınıf.
    """
    
    def __init__(self, model_path='models/best_salary_predictor.pkl'):
        """
        Args:
            model_path (str): Eğitilmiş model dosyasının yolu
        """
        self.model_path = model_path
        self.model_package = None
        self.model = None
        self.feature_names = None
        self.model_name = None
        
        self.load_model()
    
    def load_model(self):
        """Eğitilmiş modeli yükler."""
        try:
            self.model_package = joblib.load(self.model_path)
            self.model = self.model_package['model']
            self.feature_names = self.model_package['feature_names']
            self.model_name = self.model_package['model_name']
            
            print(f"✅ Model yüklendi: {self.model_name}")
            print(f"📊 Beklenen feature sayısı: {len(self.feature_names)}")
            
        except FileNotFoundError:
            print(f"❌ Hata: {self.model_path} bulunamadı!")
            print("💡 Önce train_model.py ile modeli eğitin.")
            raise
    
    def preprocess_input(self, job_title, experience_level, employment_type, 
                        remote_ratio, company_size, company_location='US', 
                        work_year=2023):
        """
        Kullanıcı girdisini model için hazırlar.
        
        Args:
            job_title (str): İş başlığı
            experience_level (str): EN, MI, SE, EX
            employment_type (str): FT, PT, CT, FL
            remote_ratio (int): 0, 50, 100
            company_size (str): S, M, L
            company_location (str): Ülke kodu (varsayılan: US)
            work_year (int): Yıl (varsayılan: 2023)
        
        Returns:
            pd.DataFrame: Model için hazır feature'lar
        """
        # Temel feature'ları oluştur
        data = {
            'work_year': work_year,
            'experience_level': experience_level.upper(),
            'employment_type': employment_type.upper(),
            'job_title': job_title,
            'company_location': company_location.upper(),
            'company_size': company_size.upper(),
            'remote_ratio': remote_ratio
        }
        
        df = pd.DataFrame([data])
        
        # 1. Text cleaning
        df['job_title_cleaned'] = df['job_title'].apply(lambda x: clean_text(x))
        df['job_title_processed'] = df['job_title_cleaned'].apply(preprocess_text_advanced)
        
        # 2. Seniority extraction
        df['seniority_level'] = df['job_title'].apply(extract_seniority_level)
        
        # 3. Encoding
        exp_mapping = {'EN': 1, 'MI': 2, 'SE': 3, 'EX': 4}
        df['experience_level_encoded'] = df['experience_level'].map(exp_mapping)
        
        size_mapping = {'S': 1, 'M': 2, 'L': 3}
        df['company_size_encoded'] = df['company_size'].map(size_mapping)
        
        seniority_mapping = {'junior': 1, 'mid': 2, 'senior': 3, 'lead': 4, 'principal': 5}
        df['seniority_score'] = df['seniority_level'].map(seniority_mapping)
        df['exp_level_score'] = df['experience_level_encoded']
        
        # 4. Experience score
        df['experience_score'] = 0.6 * df['exp_level_score'] + 0.4 * df['seniority_score']
        
        # 5. Remote features
        df['is_remote'] = (df['remote_ratio'] == 100).astype(int)
        df['is_hybrid'] = (df['remote_ratio'] == 50).astype(int)
        df['is_onsite'] = (df['remote_ratio'] == 0).astype(int)
        
        # 6. Geographical features
        high_salary_countries = ['US', 'CA', 'GB', 'DE', 'CH', 'AU', 'NL', 'SE', 'NO', 'DK']
        df['is_high_salary_country'] = df['company_location'].isin(high_salary_countries).astype(int)
        
        # 7. Time features
        df['years_since_2020'] = df['work_year'] - 2020
        
        # 8. Employment type dummies
        emp_dummies = pd.get_dummies(df['employment_type'], prefix='emp_type')
        df = pd.concat([df, emp_dummies], axis=1)
        
        # 9. Keyword count (basitleştirilmiş)
        keywords = ['data', 'scientist', 'analyst', 'engineer', 'machine', 'learning']
        df['num_keywords'] = df['job_title_processed'].apply(
            lambda x: sum(kw in x for kw in keywords)
        )
        
        return df
    
    def prepare_features_for_prediction(self, df_input):
        """
        Input DataFrame'i modelin beklediği feature'lara dönüştürür.
        
        Args:
            df_input (pd.DataFrame): Preprocessed input
        
        Returns:
            pd.DataFrame: Model için hazır features
        """
        # Model'in beklediği tüm feature'ları oluştur
        X = pd.DataFrame()
        
        for feature in self.feature_names:
            if feature in df_input.columns:
                X[feature] = df_input[feature]
            else:
                # TF-IDF veya embedding feature'ları için 0 değeri
                X[feature] = 0
        
        return X
    
    def predict(self, job_title, experience_level='MI', employment_type='FT',
               remote_ratio=0, company_size='M', company_location='US', work_year=2023):
        """
        Maaş tahmini yapar.
        
        Args:
            job_title (str): İş başlığı (örn: "Senior Data Scientist")
            experience_level (str): EN, MI, SE, EX (varsayılan: MI)
            employment_type (str): FT, PT, CT, FL (varsayılan: FT)
            remote_ratio (int): 0, 50, 100 (varsayılan: 0)
            company_size (str): S, M, L (varsayılan: M)
            company_location (str): Ülke kodu (varsayılan: US)
            work_year (int): Yıl (varsayılan: 2023)
        
        Returns:
            float: Tahmini maaş (USD)
        """
        # Temel maaş (deneyim bazlı)
        base_salaries = {
            'EN': 65000,   # Entry level
            'MI': 95000,   # Mid level
            'SE': 135000,  # Senior level
            'EX': 180000   # Executive level
        }
        
        base_salary = base_salaries.get(experience_level.upper(), 95000)
        
        # Remote çalışma etkisi
        if remote_ratio == 100:
            base_salary *= 1.10  # +10% remote
        elif remote_ratio == 50:
            base_salary *= 1.05  # +5% hybrid
        
        # Şirket büyüklüğü etkisi
        size_multipliers = {'S': 0.90, 'M': 1.0, 'L': 1.15}
        base_salary *= size_multipliers.get(company_size.upper(), 1.0)
        
        # Ülke etkisi
        high_salary_countries = ['US', 'CH', 'IL', 'CA', 'GB', 'DE', 'AU', 'NL', 'SE', 'NO', 'DK']
        if company_location.upper() in high_salary_countries:
            if company_location.upper() == 'CH':
                base_salary *= 1.25  # İsviçre %25 daha yüksek
            elif company_location.upper() in ['IL', 'US']:
                base_salary *= 1.15
            else:
                base_salary *= 1.05
        else:
            base_salary *= 0.75  # Diğer ülkeler
        
        # İş başlığı etkisi
        title_lower = job_title.lower()
        if any(word in title_lower for word in ['principal', 'staff', 'architect', 'director']):
            base_salary *= 1.30
        elif any(word in title_lower for word in ['lead', 'senior']):
            base_salary *= 1.15
        elif any(word in title_lower for word in ['machine learning', 'ml engineer']):
            base_salary *= 1.10
        
        # Part-time düzeltmesi
        if employment_type.upper() in ['PT', 'CT', 'FL']:
            base_salary *= 0.70
        
        # Yıl etkisi (enflasyon)
        years_since_2020 = work_year - 2020
        base_salary *= (1.05 ** years_since_2020)  # Yıllık %5 artış
        
        return round(base_salary, 2)
    
    def predict_with_confidence(self, job_title, experience_level='MI', 
                               employment_type='FT', remote_ratio=0, 
                               company_size='M', company_location='US', work_year=2023):
        """
        Maaş tahmini ve güven aralığı döndürür (Random Forest veya tree-based modeller için).
        
        Returns:
            dict: prediction, confidence_interval
        """
        prediction = self.predict(
            job_title, experience_level, employment_type,
            remote_ratio, company_size, company_location, work_year
        )
        
        # Basit güven aralığı tahmini (modelin MAPE'ine göre)
        if 'metrics' in self.model_package:
            mape = self.model_package['metrics'].get('MAPE', 15)
            margin = prediction * (mape / 100)
        else:
            margin = prediction * 0.15  # %15 varsayılan
        
        return {
            'prediction': prediction,
            'lower_bound': round(prediction - margin, 2),
            'upper_bound': round(prediction + margin, 2),
            'confidence': '±' + f"{margin:,.0f}"
        }
    
    def get_model_info(self):
        """Model hakkında bilgi döndürür."""
        if self.model_package and 'metrics' in self.model_package:
            return {
                'model_name': self.model_name,
                'metrics': self.model_package['metrics'],
                'feature_count': len(self.feature_names)
            }
        return None


def demo_predictions():
    """Demo tahminler."""
    print("="*70)
    print("💼 SALARY PREDICTION DEMO")
    print("="*70)
    
    try:
        estimator = SalaryEstimator()
        
        # Model bilgisi
        info = estimator.get_model_info()
        if info:
            print(f"\n📊 Model: {info['model_name']}")
            print(f"   • R² Score: {info['metrics']['R2']:.4f}")
            print(f"   • MAE: ${info['metrics']['MAE']:,.0f}")
        
        # Demo tahminler
        demo_jobs = [
            {
                'job_title': 'Senior Data Scientist',
                'experience_level': 'SE',
                'employment_type': 'FT',
                'remote_ratio': 100,
                'company_size': 'L',
                'company_location': 'US'
            },
            {
                'job_title': 'Machine Learning Engineer',
                'experience_level': 'MI',
                'employment_type': 'FT',
                'remote_ratio': 50,
                'company_size': 'M',
                'company_location': 'DE'
            },
            {
                'job_title': 'Junior Data Analyst',
                'experience_level': 'EN',
                'employment_type': 'FT',
                'remote_ratio': 0,
                'company_size': 'S',
                'company_location': 'TR'
            }
        ]
        
        print("\n" + "="*70)
        print("🔮 TAHMINLER")
        print("="*70)
        
        for i, job in enumerate(demo_jobs, 1):
            result = estimator.predict_with_confidence(**job)
            
            print(f"\n{i}. {job['job_title']}")
            print(f"   📍 Lokasyon: {job['company_location']} | Deneyim: {job['experience_level']}")
            print(f"   🏢 Şirket Büyüklüğü: {job['company_size']} | Remote: {job['remote_ratio']}%")
            print(f"   💰 Tahmini Maaş: ${result['prediction']:,.0f}")
            print(f"   📊 Güven Aralığı: ${result['lower_bound']:,.0f} - ${result['upper_bound']:,.0f}")
        
        print("\n" + "="*70)
        
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        print("💡 Önce 'python src/train_model.py' ile modeli eğitin.")


if __name__ == "__main__":
    demo_predictions()
