"""
AI Career Insights - Streamlit Web Uygulaması
---------------------------------------------
İş ilanı bilgileri girilerek maaş tahmini yapan interaktif web arayüzü.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# src klasörünü path'e ekle
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from predict_salary import SalaryEstimator
    MODEL_AVAILABLE = True
except Exception as e:
    MODEL_AVAILABLE = False
    st.error(f"⚠️ Model yüklenemedi: {e}")

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="AI Career Insights",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)


def main():
    """Ana uygulama."""
    
    # Header
    st.markdown('<div class="main-header">💼 AI Career Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">İş İlanı Metninden Akıllı Maaş Tahmini</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
        st.title("📊 Navigasyon")
        
        page = st.radio(
            "Sayfa Seçin:",
            ["🔮 Maaş Tahmini", "📈 Veri Analizi", "ℹ️ Hakkında"]
        )
        
        st.markdown("---")
        st.markdown("### 🛠️ Model Bilgisi")
        
        if MODEL_AVAILABLE:
            try:
                estimator = SalaryEstimator()
                info = estimator.get_model_info()
                if info:
                    st.success(f"✅ Model: {info['model_name']}")
                    st.metric("R² Score", f"{info['metrics']['R2']:.3f}")
                    st.metric("MAE", f"${info['metrics']['MAE']:,.0f}")
            except:
                st.warning("⚠️ Model bilgisi alınamadı")
        else:
            st.error("❌ Model yüklü değil")
    
    # Sayfa yönlendirme
    if page == "🔮 Maaş Tahmini":
        prediction_page()
    elif page == "📈 Veri Analizi":
        analytics_page()
    else:
        about_page()


def prediction_page():
    """Maaş tahmini sayfası."""
    
    st.header("🔮 Maaş Tahmini Yap")
    st.markdown("İş ilanı bilgilerini girerek tahmini maaşı öğrenin.")
    
    if not MODEL_AVAILABLE:
        st.error("❌ Model yüklenemedi. Lütfen önce modeli eğitin: `python src/train_model.py`")
        return
    
    # İki sütun layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📝 İş Detayları")
        
        job_title = st.text_input(
            "İş Başlığı",
            value="Data Scientist",
            help="Örn: Senior Data Scientist, Machine Learning Engineer"
        )
        
        experience_level = st.selectbox(
            "Deneyim Seviyesi",
            options=["EN", "MI", "SE", "EX"],
            index=1,
            format_func=lambda x: {
                "EN": "🟢 Entry Level (Junior)",
                "MI": "🟡 Mid Level",
                "SE": "🟠 Senior Level",
                "EX": "🔴 Executive Level"
            }[x]
        )
        
        employment_type = st.selectbox(
            "Çalışma Türü",
            options=["FT", "PT", "CT", "FL"],
            index=0,
            format_func=lambda x: {
                "FT": "🕐 Full-Time",
                "PT": "🕑 Part-Time",
                "CT": "📄 Contract",
                "FL": "💼 Freelance"
            }[x]
        )
    
    with col2:
        st.subheader("🏢 Şirket Bilgileri")
        
        remote_ratio = st.select_slider(
            "Uzaktan Çalışma Oranı",
            options=[0, 50, 100],
            value=0,
            format_func=lambda x: {
                0: "🏢 On-site",
                50: "🏠 Hybrid",
                100: "🌐 Remote"
            }[x]
        )
        
        company_size = st.selectbox(
            "Şirket Büyüklüğü",
            options=["S", "M", "L"],
            index=1,
            format_func=lambda x: {
                "S": "🏪 Small (< 50 çalışan)",
                "M": "🏢 Medium (50-250 çalışan)",
                "L": "🏙️ Large (250+ çalışan)"
            }[x]
        )
        
        company_location = st.selectbox(
            "Şirket Lokasyonu",
            options=["US", "GB", "DE", "CA", "FR", "ES", "NL", "CH", "AU", "TR", "Other"],
            index=0,
            format_func=lambda x: {
                "US": "🇺🇸 United States",
                "GB": "🇬🇧 United Kingdom",
                "DE": "🇩🇪 Germany",
                "CA": "🇨🇦 Canada",
                "FR": "🇫🇷 France",
                "ES": "🇪🇸 Spain",
                "NL": "🇳🇱 Netherlands",
                "CH": "🇨🇭 Switzerland",
                "AU": "🇦🇺 Australia",
                "TR": "🇹🇷 Turkey",
                "Other": "🌍 Other"
            }.get(x, x)
        )
        
        work_year = st.number_input(
            "Yıl",
            min_value=2020,
            max_value=2025,
            value=2023
        )
    
    # Tahmin butonu
    st.markdown("---")
    
    if st.button("🚀 Maaş Tahmini Yap", type="primary", use_container_width=True):
        with st.spinner("🔮 Tahmin hesaplanıyor..."):
            try:
                estimator = SalaryEstimator()
                result = estimator.predict_with_confidence(
                    job_title=job_title,
                    experience_level=experience_level,
                    employment_type=employment_type,
                    remote_ratio=remote_ratio,
                    company_size=company_size,
                    company_location=company_location,
                    work_year=work_year
                )
                
                # Sonuçları göster
                st.success("✅ Tahmin tamamlandı!")
                
                # Büyük tahmin kutusu
                st.markdown(f"""
                    <div class="prediction-box">
                        <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">💰 Tahmini Yıllık Maaş</div>
                        <div class="prediction-value">${result['prediction']:,.0f}</div>
                        <div style="font-size: 1rem; margin-top: 1rem; opacity: 0.9;">
                            Güven Aralığı: ${result['lower_bound']:,.0f} - ${result['upper_bound']:,.0f}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Detaylı metrikler
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "📊 Tahmini Maaş",
                        f"${result['prediction']:,.0f}",
                        help="Model tarafından hesaplanan tahmini yıllık maaş"
                    )
                
                with col2:
                    st.metric(
                        "📉 Alt Sınır",
                        f"${result['lower_bound']:,.0f}",
                        help="Güven aralığının alt sınırı"
                    )
                
                with col3:
                    st.metric(
                        "📈 Üst Sınır",
                        f"${result['upper_bound']:,.0f}",
                        help="Güven aralığının üst sınırı"
                    )
                
                # Aylık maaş hesaplama
                st.markdown("---")
                st.subheader("💵 Aylık ve Haftalık Hesaplamalar")
                
                monthly = result['prediction'] / 12
                weekly = result['prediction'] / 52
                
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"**Aylık:** ${monthly:,.0f}")
                with col2:
                    st.info(f"**Haftalık:** ${weekly:,.0f}")
                
            except Exception as e:
                st.error(f"❌ Tahmin sırasında hata oluştu: {e}")


def analytics_page():
    """Veri analizi sayfası."""
    
    st.header("📈 Veri Analizi ve İstatistikler")
    
    try:
        # Veriyi yükle
        df = pd.read_csv('data/processed/salaries_processed.csv')
        
        st.success(f"✅ Veri yüklendi: {len(df)} kayıt")
        
        # Genel istatistikler
        st.subheader("📊 Genel İstatistikler")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Ortalama Maaş", f"${df['salary_in_usd'].mean():,.0f}")
        with col2:
            st.metric("Medyan Maaş", f"${df['salary_in_usd'].median():,.0f}")
        with col3:
            st.metric("En Yüksek Maaş", f"${df['salary_in_usd'].max():,.0f}")
        with col4:
            st.metric("En Düşük Maaş", f"${df['salary_in_usd'].min():,.0f}")
        
        st.markdown("---")
        
        # Grafikler
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Deneyim", "🏠 Remote", "🏢 Şirket Büyüklüğü", "🌍 Lokasyon"])
        
        with tab1:
            st.subheader("Deneyim Seviyesine Göre Maaş Dağılımı")
            
            exp_avg = df.groupby('experience_level')['salary_in_usd'].mean().sort_values(ascending=False)
            
            fig = px.bar(
                x=exp_avg.index,
                y=exp_avg.values,
                labels={'x': 'Deneyim Seviyesi', 'y': 'Ortalama Maaş ($)'},
                color=exp_avg.values,
                color_continuous_scale='Blues'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("Uzaktan Çalışma Oranına Göre Maaş")
            
            remote_avg = df.groupby('remote_ratio')['salary_in_usd'].mean()
            
            fig = px.bar(
                x=['On-site', 'Hybrid', 'Remote'],
                y=remote_avg.values,
                labels={'x': 'Çalışma Şekli', 'y': 'Ortalama Maaş ($)'},
                color=remote_avg.values,
                color_continuous_scale='Greens'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Şirket Büyüklüğüne Göre Maaş")
            
            size_avg = df.groupby('company_size')['salary_in_usd'].mean()
            
            fig = px.bar(
                x=['Small', 'Medium', 'Large'],
                y=size_avg.values,
                labels={'x': 'Şirket Büyüklüğü', 'y': 'Ortalama Maaş ($)'},
                color=size_avg.values,
                color_continuous_scale='Reds'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("En Yüksek Maaşlı 10 Ülke")
            
            if 'company_location' in df.columns:
                country_avg = df.groupby('company_location')['salary_in_usd'].mean().sort_values(ascending=False).head(10)
                
                fig = px.bar(
                    x=country_avg.values,
                    y=country_avg.index,
                    orientation='h',
                    labels={'x': 'Ortalama Maaş ($)', 'y': 'Ülke'},
                    color=country_avg.values,
                    color_continuous_scale='Viridis'
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.warning("⚠️ İşlenmiş veri bulunamadı. Önce veri ön işleme adımlarını çalıştırın.")
    except Exception as e:
        st.error(f"❌ Hata: {e}")


def about_page():
    """Hakkında sayfası."""
    
    st.header("ℹ️ Proje Hakkında")
    
    st.markdown("""
    ## 💼 AI Career Insights
    
    **İş İlanı Metninden Akıllı Maaş Tahmini Projesi**
    
    ### 🎯 Proje Amacı
    
    Bu proje, **Natural Language Processing (NLP)** ve **Machine Learning** tekniklerini birleştirerek
    iş ilanlarından maaş tahmini yapan akıllı bir sistem geliştirmeyi amaçlar.
    
    ### 📊 Kullanılan Dataset
    
    - **Kaynak:** [Kaggle - Data Science Job Salaries](https://www.kaggle.com/datasets/ruchi798/data-science-job-salaries)
    - **Boyut:** 600+ kayıt
    - **Yıllar:** 2020-2023
    - **Hedef:** salary_in_usd
    
    ### 🛠️ Teknoloji Yığını
    
    - **Veri İşleme:** Pandas, NumPy
    - **Machine Learning:** Scikit-learn, XGBoost, CatBoost
    - **NLP:** NLTK, Sentence-Transformers, TF-IDF
    - **Görselleştirme:** Matplotlib, Seaborn, Plotly
    - **Web Framework:** Streamlit
    - **Model Persistence:** Joblib
    
    ### 🧠 Machine Learning Modelleri
    
    Proje kapsamında şu modeller eğitildi ve karşılaştırıldı:
    
    1. ✅ **Linear Regression** (Baseline)
    2. ✅ **Ridge & Lasso Regression**
    3. 🌲 **Random Forest Regressor**
    4. 🚀 **XGBoost**
    5. 🐱 **CatBoost**
    
    ### 🔧 Feature Engineering
    
    - **Seniority Level Extraction:** İş başlığından kıdem seviyesi çıkarma
    - **Experience Score:** Deneyim bazlı kompozit skor
    - **TF-IDF Vectorization:** İş başlıklarının vektör temsili
    - **Geographical Features:** Yüksek maaşlı ülke işaretleme
    - **Remote Work Features:** Çalışma şekli kodlaması
    
    ### 📈 Model Performansı
    
    En iyi model seçimi **R² Score** ve **MAE** metriklerine göre yapılır.
    
    ### 👨‍💻 Geliştirme Aşamaları
    
    1. ✅ Veri Keşfi (EDA)
    2. ✅ Veri Ön İşleme
    3. ✅ Özellik Mühendisliği
    4. ✅ Model Eğitimi
    5. ✅ Model Karşılaştırması
    6. ✅ Web Uygulaması
    
    ### 📝 Lisans
    
    MIT License
    
    ### 🤝 Katkı
    
    Pull request'ler memnuniyetle karşılanır!
    
    ---
    
    **⭐ Projeyi beğendiyseniz GitHub'da yıldız vermeyi unutmayın!**
    """)


if __name__ == "__main__":
    main()
