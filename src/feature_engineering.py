"""
Özellik Mühendisliği (Feature Engineering) Modülü
-------------------------------------------------
Bu modül, ham veriden yeni özellikler türetir ve NLP işlemlerini gerçekleştirir.

Fonksiyonlar:
- extract_seniority_level(): İş başlığından kıdem seviyesi çıkarır
- create_experience_score(): Deneyim skoru oluşturur
- extract_job_keywords(): İş başlığından anahtar kelimeler çıkarır
- get_tfidf_features(): TF-IDF vektörleri oluşturur
- get_sentence_embeddings(): BERT embeddings oluşturur
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# NLTK verilerini indir (ilk kullanımda)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("📥 NLTK stopwords indiriliyor...")
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)


def extract_seniority_level(job_title):
    """
    İş başlığından kıdem seviyesini çıkarır.
    
    Args:
        job_title (str): İş başlığı
        
    Returns:
        str: 'junior', 'mid', 'senior', 'lead', 'principal'
    """
    if pd.isna(job_title):
        return 'mid'
    
    title_lower = str(job_title).lower()
    
    # Seniority keywords
    seniority_keywords = {
        'junior': ['junior', 'jr', 'entry', 'associate', 'intern'],
        'senior': ['senior', 'sr', 'expert', 'advanced'],
        'lead': ['lead', 'principal', 'staff', 'head', 'chief', 'director', 'vp', 'manager'],
        'principal': ['principal', 'architect', 'chief', 'director', 'vp', 'cto', 'cdo']
    }
    
    # Principal/Lead önce kontrol edilmeli (daha spesifik)
    for keyword in seniority_keywords['principal']:
        if keyword in title_lower:
            return 'principal'
    
    for keyword in seniority_keywords['lead']:
        if keyword in title_lower:
            return 'lead'
    
    for keyword in seniority_keywords['senior']:
        if keyword in title_lower:
            return 'senior'
    
    for keyword in seniority_keywords['junior']:
        if keyword in title_lower:
            return 'junior'
    
    return 'mid'


def create_experience_score(df):
    """
    Experience level ve seniority level'dan birleşik skor oluşturur.
    
    Args:
        df (pd.DataFrame): Veri
        
    Returns:
        pd.Series: Experience score
    """
    print("\n🎯 Experience Score Oluşturuluyor...")
    
    # Experience level skorları
    exp_scores = {'EN': 1, 'MI': 2, 'SE': 3, 'EX': 4}
    
    # Seniority level skorları
    seniority_scores = {'junior': 1, 'mid': 2, 'senior': 3, 'lead': 4, 'principal': 5}
    
    # Her ikisinin ağırlıklı ortalaması
    df['exp_level_score'] = df['experience_level'].map(exp_scores)
    df['seniority_score'] = df['seniority_level'].map(seniority_scores)
    
    # Composite score (0.6 weight for official exp_level, 0.4 for extracted seniority)
    df['experience_score'] = (
        0.6 * df['exp_level_score'] + 
        0.4 * df['seniority_score']
    )
    
    print(f"   ✓ Experience score oluşturuldu (range: {df['experience_score'].min():.1f} - {df['experience_score'].max():.1f})")
    
    return df['experience_score']


def extract_job_keywords(job_title):
    """
    İş başlığından önemli anahtar kelimeleri çıkarır.
    
    Args:
        job_title (str): İş başlığı
        
    Returns:
        list: Anahtar kelimeler listesi
    """
    if pd.isna(job_title):
        return []
    
    # Önemli rol keywords
    role_keywords = [
        'data', 'scientist', 'analyst', 'engineer', 'machine', 'learning', 'ml',
        'ai', 'artificial', 'intelligence', 'deep', 'nlp', 'computer', 'vision',
        'research', 'developer', 'architect', 'consultant', 'specialist',
        'analytics', 'business', 'intelligence', 'bi', 'big', 'etl', 'pipeline'
    ]
    
    title_lower = str(job_title).lower()
    found_keywords = [kw for kw in role_keywords if kw in title_lower]
    
    return found_keywords


def get_tfidf_features(df, column='job_title_cleaned', max_features=50):
    """
    TF-IDF vektörlerini oluşturur.
    
    Args:
        df (pd.DataFrame): Veri
        column (str): TF-IDF uygulanacak sütun
        max_features (int): Maksimum özellik sayısı
        
    Returns:
        pd.DataFrame: TF-IDF özellikleri eklenmiş veri
        TfidfVectorizer: Eğitilmiş vectorizer
    """
    print(f"\n📊 TF-IDF Features Oluşturuluyor ({column})...")
    
    # TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # unigrams ve bigrams
        min_df=2,  # En az 2 dokümanda geçmeli
        stop_words='english'
    )
    
    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(df[column].fillna(''))
    
    # DataFrame'e dönüştür
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'tfidf_{word}' for word in vectorizer.get_feature_names_out()]
    )
    
    print(f"   ✓ {tfidf_df.shape[1]} TF-IDF features oluşturuldu")
    print(f"   • Top 10 kelime: {list(vectorizer.get_feature_names_out()[:10])}")
    
    # Original DataFrame ile birleştir
    df_with_tfidf = pd.concat([df.reset_index(drop=True), tfidf_df], axis=1)
    
    return df_with_tfidf, vectorizer


def get_sentence_embeddings(df, column='job_title_cleaned', model_name='all-MiniLM-L6-v2'):
    """
    Sentence-BERT kullanarak embedding vektörleri oluşturur.
    
    Args:
        df (pd.DataFrame): Veri
        column (str): Embedding uygulanacak sütun
        model_name (str): Sentence-Transformer model adı
        
    Returns:
        pd.DataFrame: Embedding özellikleri eklenmiş veri
        SentenceTransformer: Yüklü model
    """
    print(f"\n🤖 Sentence Embeddings Oluşturuluyor ({model_name})...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # Model yükle
        model = SentenceTransformer(model_name)
        
        # Embeddings oluştur
        sentences = df[column].fillna('').tolist()
        embeddings = model.encode(sentences, show_progress_bar=True)
        
        # DataFrame'e dönüştür
        embedding_df = pd.DataFrame(
            embeddings,
            columns=[f'embedding_{i}' for i in range(embeddings.shape[1])]
        )
        
        print(f"   ✓ {embeddings.shape[1]}D embeddings oluşturuldu")
        
        # Original DataFrame ile birleştir
        df_with_embeddings = pd.concat([df.reset_index(drop=True), embedding_df], axis=1)
        
        return df_with_embeddings, model
        
    except ImportError:
        print("   ⚠️  sentence-transformers yüklü değil. TF-IDF kullanılacak.")
        print("   💡 Yüklemek için: pip install sentence-transformers")
        return df, None


def preprocess_text_advanced(text):
    """
    Gelişmiş metin ön işleme (stopwords removal, lemmatization).
    
    Args:
        text (str): İşlenecek metin
        
    Returns:
        str: İşlenmiş metin
    """
    if pd.isna(text):
        return ""
    
    # Lowercase ve temizleme
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenization
    tokens = text.split()
    
    # Stopwords removal
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)


def create_geographical_features(df):
    """
    Coğrafi özellikler oluşturur (ülke gruplamaları, high-salary regions).
    
    Args:
        df (pd.DataFrame): Veri
        
    Returns:
        pd.DataFrame: Coğrafi özellikler eklenmiş veri
    """
    print("\n🌍 Coğrafi Özellikler Oluşturuluyor...")
    
    # High-salary ülkeler
    high_salary_countries = ['US', 'CA', 'GB', 'DE', 'CH', 'AU', 'NL', 'SE', 'NO', 'DK']
    
    if 'company_location' in df.columns:
        df['is_high_salary_country'] = df['company_location'].isin(high_salary_countries).astype(int)
        print(f"   ✓ is_high_salary_country feature oluşturuldu")
    
    if 'employee_residence' in df.columns:
        df['employee_in_high_salary_country'] = df['employee_residence'].isin(high_salary_countries).astype(int)
        print(f"   ✓ employee_in_high_salary_country feature oluşturuldu")
    
    # Location match (çalışan ve şirket aynı ülkede mi?)
    if 'employee_residence' in df.columns and 'company_location' in df.columns:
        df['same_location'] = (df['employee_residence'] == df['company_location']).astype(int)
        print(f"   ✓ same_location feature oluşturuldu")
    
    return df


def feature_engineering_pipeline(df, use_embeddings=False):
    """
    Tam feature engineering pipeline'ı.
    
    Args:
        df (pd.DataFrame): İşlenecek veri
        use_embeddings (bool): Sentence embeddings kullan (yavaş ama güçlü)
        
    Returns:
        pd.DataFrame: Özellikler eklenmiş veri
        dict: Modeller ve transformers
    """
    print("="*60)
    print("🔧 FEATURE ENGINEERING PIPELINE BAŞLADI")
    print("="*60)
    
    df_fe = df.copy()
    artifacts = {}
    
    # 1. Seniority level extraction
    if 'job_title' in df_fe.columns:
        print("\n🎓 Seniority Level Extraction:")
        df_fe['seniority_level'] = df_fe['job_title'].apply(extract_seniority_level)
        print(f"   ✓ Seniority levels: {df_fe['seniority_level'].value_counts().to_dict()}")
    
    # 2. Experience score
    if 'experience_level' in df_fe.columns and 'seniority_level' in df_fe.columns:
        df_fe['experience_score'] = create_experience_score(df_fe)
    
    # 3. Job keywords extraction
    if 'job_title' in df_fe.columns:
        print("\n🔍 Job Keywords Extraction:")
        df_fe['job_keywords'] = df_fe['job_title'].apply(extract_job_keywords)
        df_fe['num_keywords'] = df_fe['job_keywords'].apply(len)
        print(f"   ✓ Ortalama keyword sayısı: {df_fe['num_keywords'].mean():.1f}")
    
    # 4. Advanced text preprocessing
    if 'job_title_cleaned' in df_fe.columns:
        print("\n🧹 Advanced Text Preprocessing:")
        df_fe['job_title_processed'] = df_fe['job_title_cleaned'].apply(preprocess_text_advanced)
        print(f"   ✓ {len(df_fe)} başlık işlendi")
    
    # 5. TF-IDF or Embeddings
    if use_embeddings and 'job_title_processed' in df_fe.columns:
        df_fe, model = get_sentence_embeddings(df_fe, 'job_title_processed')
        artifacts['embedding_model'] = model
    elif 'job_title_processed' in df_fe.columns:
        df_fe, vectorizer = get_tfidf_features(df_fe, 'job_title_processed', max_features=30)
        artifacts['tfidf_vectorizer'] = vectorizer
    
    # 6. Geographical features
    df_fe = create_geographical_features(df_fe)
    
    # 7. Additional features
    print("\n➕ Ek Özellikler Oluşturuluyor...")
    
    # Work year features
    if 'work_year' in df_fe.columns:
        df_fe['years_since_2020'] = df_fe['work_year'] - 2020
        print(f"   ✓ years_since_2020 feature oluşturuldu")
    
    print("\n" + "="*60)
    print("✅ FEATURE ENGINEERING TAMAMLANDI!")
    print(f"📊 Final feature sayısı: {df_fe.shape[1]}")
    print("="*60)
    
    return df_fe, artifacts


if __name__ == "__main__":
    # Test pipeline
    print("🧪 Feature Engineering Pipeline Test\n")
    
    # Örnek veri oluştur
    test_data = {
        'job_title': ['Senior Data Scientist', 'Machine Learning Engineer', 'Junior Data Analyst'],
        'job_title_cleaned': ['senior data scientist', 'machine learning engineer', 'junior data analyst'],
        'experience_level': ['SE', 'MI', 'EN'],
        'work_year': [2023, 2022, 2021],
        'company_location': ['US', 'GB', 'TR'],
        'employee_residence': ['US', 'US', 'TR']
    }
    
    df_test = pd.DataFrame(test_data)
    df_result, artifacts = feature_engineering_pipeline(df_test, use_embeddings=False)
    
    print("\n📋 Oluşturulan Features:")
    print(df_result.columns.tolist())
