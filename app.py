
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Konfigurasi Halaman ──────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🔮",
    layout="wide"
)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("churn_model_bundle.pkl")

bundle = load_model()
model       = bundle["model"]
scaler      = bundle["scaler"]
feature_names = bundle["feature_names"]
top_features  = bundle["top_features"]
top_idx       = bundle["top_idx"]

# ── Judul ────────────────────────────────────────────────────
st.title("🔮 Customer Churn Prediction App")
st.markdown("""
Aplikasi ini memprediksi apakah seorang pelanggan akan **churn** (berhenti menggunakan layanan)
berdasarkan data profil dan perilaku mereka.
""")

st.divider()

# ── Sidebar — Input Fitur ────────────────────────────────────
st.sidebar.header("📋 Input Data Pelanggan")

with st.sidebar:
    st.subheader(" Demografi")
    age              = st.slider("Usia", 18, 80, 35)
    is_premium_user  = st.selectbox("Status Premium", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    total_visits     = st.number_input("Total Kunjungan", 0, 500, 50)

    st.subheader(" Aktivitas")
    avg_session_time  = st.slider("Rata-rata Waktu Sesi (menit)", 0.0, 60.0, 15.0, 0.5)
    pages_per_session = st.slider("Halaman per Sesi", 1.0, 20.0, 5.0, 0.5)
    email_open_rate   = st.slider("Email Open Rate", 0.0, 1.0, 0.5, 0.01)
    email_click_rate  = st.slider("Email Click Rate", 0.0, 1.0, 0.2, 0.01)

    st.subheader(" Transaksi")
    total_spent       = st.number_input("Total Pengeluaran (Rp)", 0.0, 10000.0, 500.0)
    avg_order_value   = st.number_input("Rata-rata Nilai Order", 0.0, 1000.0, 100.0)
    discount_used     = st.selectbox("Gunakan Diskon", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    last_3_month_purchase_freq = st.slider("Frekuensi Beli 3 Bulan Terakhir", 0, 30, 5)

    st.subheader(" Layanan")
    support_tickets   = st.number_input("Jumlah Tiket Support", 0, 20, 2)
    refund_requested  = st.selectbox("Permintaan Refund", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    delivery_delay_days = st.slider("Keterlambatan Pengiriman (hari)", 0, 30, 3)
    satisfaction_score  = st.slider("Skor Kepuasan", 1.0, 5.0, 3.5, 0.1)
    nps_score           = st.slider("NPS Score", -100, 100, 20)

    st.subheader(" Marketing")
    marketing_spend_per_user = st.number_input("Biaya Marketing per User", 0.0, 500.0, 25.0)
    lifetime_value           = st.number_input("Lifetime Value", 0.0, 20000.0, 1500.0)

    predict_btn = st.button("🔮 Prediksi Sekarang", use_container_width=True, type="primary")

# ── Kolom Utama ─────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(" Penjelasan Fitur")
    feature_desc = {
        "age": "Usia pelanggan",
        "is_premium_user": "Apakah pelanggan pengguna premium (1=Ya, 0=Tidak)",
        "total_visits": "Total kunjungan ke platform",
        "avg_session_time": "Rata-rata durasi sesi (menit)",
        "pages_per_session": "Rata-rata halaman yang dikunjungi per sesi",
        "email_open_rate": "Persentase email yang dibuka oleh pelanggan",
        "email_click_rate": "Persentase klik pada email marketing",
        "total_spent": "Total pengeluaran pelanggan",
        "avg_order_value": "Rata-rata nilai per transaksi",
        "discount_used": "Apakah pelanggan menggunakan diskon",
        "support_tickets": "Jumlah tiket support yang dibuat",
        "refund_requested": "Apakah pelanggan pernah mengajukan refund",
        "delivery_delay_days": "Rata-rata keterlambatan pengiriman",
        "satisfaction_score": "Skor kepuasan pelanggan (1-5)",
        "nps_score": "Net Promoter Score (-100 s/d 100)",
        "marketing_spend_per_user": "Biaya pemasaran yang dikeluarkan per pelanggan",
        "lifetime_value": "Estimasi nilai pelanggan selama berlangganan",
        "last_3_month_purchase_freq": "Frekuensi pembelian dalam 3 bulan terakhir",
    }
    desc_df = pd.DataFrame(list(feature_desc.items()), columns=["Fitur", "Keterangan"])
    st.dataframe(desc_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader(" Hasil Prediksi")
    if predict_btn:
        # Buat input dict lengkap dengan nilai default
        input_data = {f: 0 for f in feature_names}
        input_data.update({
            'age': age, 'is_premium_user': is_premium_user, 'total_visits': total_visits,
            'avg_session_time': avg_session_time, 'pages_per_session': pages_per_session,
            'email_open_rate': email_open_rate, 'email_click_rate': email_click_rate,
            'total_spent': total_spent, 'avg_order_value': avg_order_value,
            'discount_used': discount_used, 'support_tickets': support_tickets,
            'refund_requested': refund_requested, 'delivery_delay_days': delivery_delay_days,
            'satisfaction_score': satisfaction_score, 'nps_score': nps_score,
            'marketing_spend_per_user': marketing_spend_per_user,
            'lifetime_value': lifetime_value,
            'last_3_month_purchase_freq': last_3_month_purchase_freq
        })

        input_df = pd.DataFrame([input_data])[feature_names]
        input_scaled = scaler.transform(input_df)
        input_top    = input_scaled[:, top_idx]

        prediction = model.predict(input_top)[0]
        proba      = model.predict_proba(input_top)[0]

        churn_prob    = proba[1] * 100
        no_churn_prob = proba[0] * 100

        if prediction == 1:
            st.error(" **PELANGGAN BERPOTENSI CHURN!**")
            st.metric("Probabilitas Churn", f"{churn_prob:.1f}%")
        else:
            st.success(" **PELANGGAN TIDAK CHURN**")
            st.metric("Probabilitas Tidak Churn", f"{no_churn_prob:.1f}%")

        # Gauge chart
        fig, ax = plt.subplots(figsize=(4, 3))
        bars = ax.barh(["Tidak Churn", "Churn"], [no_churn_prob, churn_prob],
                       color=["#2ECC71", "#E74C3C"])
        for bar, val in zip(bars, [no_churn_prob, churn_prob]):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va="center", fontweight="bold")
        ax.set_xlim(0, 115)
        ax.set_xlabel("Probabilitas (%)")
        ax.set_title("Probabilitas Prediksi", fontweight="bold")
        st.pyplot(fig)
        plt.close()

        # Rekomendasi
        st.subheader("Rekomendasi")
        if prediction == 1:
            st.markdown("""
            - Berikan **penawaran diskon** atau loyalty reward
            - Hubungi pelanggan untuk menanyakan kepuasan
            - Tawarkan upgrade langganan dengan harga spesial
            - Kirim email re-engagement yang personal
            """)
        else:
            st.markdown("""
            - Pelanggan dalam kondisi baik
            - Pertahankan kualitas layanan
            - Pertimbangkan upsell produk premium
            """)
    else:
        st.info(" Isi data di sidebar dan klik **Prediksi Sekarang**")

st.divider()
st.caption("UAS Bengkel Koding Data Science — Universitas Dian Nuswantoro")
