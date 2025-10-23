"""
Veri Ön İşleme Modülü
--------------------
Bu modül, ham veriyi temizlemek ve model eğitimi için hazırlamak üzere tasarlanmıştır.

Fonksiyonlar:
- load_data(): Ham veriyi yükler
- handle_missing_values(): Eksik değerleri işler
- remove_outliers(): Aykırı değerleri tespit eder ve temizler
- encode_categorical(): Kategorik değişkenleri encode eder
- clean_text(): Metin verilerini temizler
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import re
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path='data/raw/salaries.csv'):
    """
    Ham veriyi yükler ve ilk incelemeleri yapar.
    
    Args:
        file_path (str): Veri dosyasının yolu
        
    Returns:
        pd.DataFrame: Yüklenen veri
    """
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Veri başarıyla yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
        print(f"\n📊 Sütunlar: {list(df.columns)}")
        return df
    except FileNotFoundError:
        print(f"❌ Hata: {file_path} bulunamadı!")
        print("💡 Önce Kaggle'dan veriyi indirin:")
        print("   kaggle datasets download -d ruchi798/data-science-job-salaries")
        return None


def handle_missing_values(df):
    """
    Eksik değerleri tespit eder ve işler.
    
    Args:
        df (pd.DataFrame): İşlenecek veri
        
    Returns:
        pd.DataFrame: Eksik değerleri işlenmiş veri
    """
    print("\n🔍 Eksik Değer Analizi:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✅ Eksik değer bulunamadı!")
    else:
        print(missing[missing > 0])
        
        # Numerik sütunlar için median ile doldur
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"   ✓ {col}: Median ile dolduruldu")
        
        # Kategorik sütunlar için mode ile doldur
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"   ✓ {col}: Mode ile dolduruldu")
    
    return df


def remove_outliers(df, column='salary_in_usd', method='iqr', threshold=1.5):
    """
    Belirtilen sütundaki aykırı değerleri temizler.
    
    Args:
        df (pd.DataFrame): İşlenecek veri
        column (str): Aykırı değer kontrolü yapılacak sütun
        method (str): 'iqr' veya 'zscore'
        threshold (float): IQR için çarpan (varsayılan 1.5)
        
    Returns:
        pd.DataFrame: Aykırı değerleri temizlenmiş veri
    """
    print(f"\n🎯 Aykırı Değer Temizleme ({column}):")
    original_count = len(df)
    
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        df_cleaned = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
        removed = original_count - len(df_cleaned)
        
        print(f"   • Alt sınır: ${lower_bound:,.0f}")
        print(f"   • Üst sınır: ${upper_bound:,.0f}")
        print(f"   • Kaldırılan kayıt: {removed} ({removed/original_count*100:.1f}%)")
        
    elif method == 'zscore':
        from scipy import stats
        z_scores = np.abs(stats.zscore(df[column]))
        df_cleaned = df[z_scores < 3]
        removed = original_count - len(df_cleaned)
        print(f"   • Z-Score > 3 olan kayıtlar kaldırıldı: {removed}")
    
    return df_cleaned


def encode_categorical(df, encoding_type='onehot'):
    """
    Kategorik değişkenleri encode eder.
    
    Args:
        df (pd.DataFrame): İşlenecek veri
        encoding_type (str): 'onehot', 'label' veya 'ordinal'
        
    Returns:
        pd.DataFrame: Encode edilmiş veri
        dict: Encoder'ların sözlüğü
    """
    print(f"\n🔢 Kategorik Değişken Encoding ({encoding_type}):")
    
    encoders = {}
    df_encoded = df.copy()
    
    # Ordinal encoding için company_size
    if 'company_size' in df.columns:
        size_mapping = {'S': 1, 'M': 2, 'L': 3}
        df_encoded['company_size_encoded'] = df['company_size'].map(size_mapping)
        print(f"   ✓ company_size: Ordinal encoding (S=1, M=2, L=3)")
        encoders['company_size'] = size_mapping
    
    # Label encoding için experience_level
    if 'experience_level' in df.columns:
        exp_mapping = {'EN': 1, 'MI': 2, 'SE': 3, 'EX': 4}
        df_encoded['experience_level_encoded'] = df['experience_level'].map(exp_mapping)
        print(f"   ✓ experience_level: Label encoding (EN=1, MI=2, SE=3, EX=4)")
        encoders['experience_level'] = exp_mapping
    
    # Employment type için one-hot encoding
    if 'employment_type' in df.columns and encoding_type == 'onehot':
        df_encoded = pd.get_dummies(df_encoded, columns=['employment_type'], prefix='emp_type')
        print(f"   ✓ employment_type: One-hot encoding")
    
    # Remote ratio kategorileri
    if 'remote_ratio' in df.columns:
        df_encoded['is_remote'] = (df['remote_ratio'] == 100).astype(int)
        df_encoded['is_hybrid'] = (df['remote_ratio'] == 50).astype(int)
        df_encoded['is_onsite'] = (df['remote_ratio'] == 0).astype(int)
        print(f"   ✓ remote_ratio: Binary features (is_remote, is_hybrid, is_onsite)")
    
    return df_encoded, encoders


def clean_text(text):
    """
    Metin verisini temizler (lowercase, özel karakterler, vb.)
    
    Args:
        text (str): Temizlenecek metin
        
    Returns:
        str: Temizlenmiş metin
    """
    if pd.isna(text):
        return ""
    
    # Lowercase
    text = str(text).lower()
    
    # Özel karakterleri kaldır (sadece harf, rakam ve boşluk bırak)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Çoklu boşlukları tek boşluğa indir
    text = re.sub(r'\s+', ' ', text)
    
    # Baş ve sondaki boşlukları kaldır
    text = text.strip()
    
    return text


def preprocess_pipeline(file_path='data/raw/salaries.csv', 
                       remove_outliers_flag=True,
                       save_processed=True):
    """
    Tam veri ön işleme pipeline'ı.
    
    Args:
        file_path (str): Ham veri dosyasının yolu
        remove_outliers_flag (bool): Aykırı değerleri kaldır
        save_processed (bool): İşlenmiş veriyi kaydet
        
    Returns:
        pd.DataFrame: İşlenmiş veri
        dict: Encoder'lar ve metadata
    """
    print("="*60)
    print("🚀 VERİ ÖN İŞLEME PIPELINE BAŞLADI")
    print("="*60)
    
    # 1. Veriyi yükle
    df = load_data(file_path)
    if df is None:
        return None, None
    
    # 2. Eksik değerleri işle
    df = handle_missing_values(df)
    
    # 3. Aykırı değerleri temizle
    if remove_outliers_flag and 'salary_in_usd' in df.columns:
        df = remove_outliers(df, column='salary_in_usd')
    
    # 4. Metin sütunlarını temizle
    if 'job_title' in df.columns:
        print("\n🧹 Metin Temizleme (job_title):")
        df['job_title_cleaned'] = df['job_title'].apply(clean_text)
        print(f"   ✓ {len(df)} iş başlığı temizlendi")
    
    # 5. Kategorik encoding
    df_processed, encoders = encode_categorical(df)
    
    # 6. İşlenmiş veriyi kaydet
    if save_processed:
        output_path = 'data/processed/salaries_processed.csv'
        df_processed.to_csv(output_path, index=False)
        print(f"\n💾 İşlenmiş veri kaydedildi: {output_path}")
    
    print("\n" + "="*60)
    print("✅ VERİ ÖN İŞLEME TAMAMLANDI!")
    print(f"📊 Final boyut: {df_processed.shape[0]} satır, {df_processed.shape[1]} sütun")
    print("="*60)
    
    return df_processed, encoders


if __name__ == "__main__":
    # Test pipeline
    df_processed, encoders = preprocess_pipeline()
    
    if df_processed is not None:
        print("\n📈 İşlenmiş Veri Özeti:")
        print(df_processed.info())
        print("\n💰 Maaş İstatistikleri:")
        print(df_processed['salary_in_usd'].describe())
