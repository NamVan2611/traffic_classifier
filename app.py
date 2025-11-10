"""
Streamlit HMI application for traffic classification.
Allows users to input data manually or upload CSV files, select models, and view results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import load_model, plot_confusion_matrix, export_results_to_excel
import os

# Page configuration
st.set_page_config(
    page_title="Phân loại tình trạng giao thông",
    page_icon="🚦",
    layout="wide"
)

# Title
st.title("Hệ thống Phân loại Tình trạng Giao thông")
st.markdown("---")

# Sidebar for model selection and data input
st.sidebar.header("⚙️ Cài đặt")

# Model selection
model_options = {
    'SVM': 'SVM',
    'DecisionTree': 'Decision Tree',
    'ANN': 'Artificial Neural Network'
}
selected_model_name = st.sidebar.selectbox(
    "Chọn mô hình:",
    options=list(model_options.keys()),
    format_func=lambda x: model_options[x]
)

# Load model
@st.cache_resource
def load_trained_model(model_name):
    """Load trained model and scaler with caching."""
    try:
        model, scaler = load_model(model_name)
        return model, scaler
    except FileNotFoundError:
        st.error(f"⚠️ Mô hình {model_name} chưa được huấn luyện. Vui lòng chạy train_models.py trước.")
        return None, None

model, scaler = load_trained_model(selected_model_name)

# Data input method
st.sidebar.markdown("### 📊 Nhập dữ liệu")
input_method = st.sidebar.radio(
    "Chọn phương thức nhập dữ liệu:",
    ["Nhập thủ công", "Tải file CSV"]
)

# Status labels
status_labels = {
    0: "✅ Bình thường",
    1: "⚠️ Ùn tắc nhẹ",
    2: "🔴 Ùn tắc nặng"
}

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📥 Nhập dữ liệu")
    
    if input_method == "Nhập thủ công":
        speed = st.number_input(
            "Tốc độ (km/h):",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=1.0,
            help="Nhập tốc độ của xe (0-200 km/h)"
        )
        
        density = st.number_input(
            "Mật độ xe (xe/km):",
            min_value=0.0,
            max_value=200.0,
            value=30.0,
            step=1.0,
            help="Nhập mật độ xe trên đường (0-200 xe/km)"
        )
        
        input_data = pd.DataFrame({
            'speed_kmh': [speed],
            'density_veh_per_km': [density]
        })
        
        # Predict button
        if st.button("🔍 Phân loại", type="primary", use_container_width=True):
            if model is not None and scaler is not None:
                # Preprocess input
                X_input = input_data[['speed_kmh', 'density_veh_per_km']].values
                X_scaled = scaler.transform(X_input)
                
                # Predict
                prediction = model.predict(X_scaled)[0]
                probability = model.predict_proba(X_scaled)[0] if hasattr(model, 'predict_proba') else None
                
                # Store results in session state
                st.session_state.prediction = prediction
                st.session_state.probability = probability
                st.session_state.input_data = input_data
                st.rerun()
    
    else:  # Upload CSV
        uploaded_file = st.file_uploader(
            "Chọn file CSV:",
            type=['csv'],
            help="File CSV phải có các cột: speed_kmh, density_veh_per_km"
        )
        
        if uploaded_file is not None:
            try:
                input_data = pd.read_csv(uploaded_file)
                
                # Check required columns
                required_cols = ['speed_kmh', 'density_veh_per_km']
                if not all(col in input_data.columns for col in required_cols):
                    st.error(f"❌ File CSV phải chứa các cột: {', '.join(required_cols)}")
                else:
                    st.success(f"✅ Đã tải {len(input_data)} mẫu dữ liệu")
                    st.dataframe(input_data.head(), use_container_width=True)
                    
                    # Predict button for CSV
                    if st.button("🔍 Phân loại tất cả", type="primary", use_container_width=True):
                        if model is not None and scaler is not None:
                            # Preprocess input
                            X_input = input_data[required_cols].values
                            X_scaled = scaler.transform(X_input)
                            
                            # Predict
                            predictions = model.predict(X_scaled)
                            probabilities = model.predict_proba(X_scaled) if hasattr(model, 'predict_proba') else None
                            
                            # Add predictions to dataframe
                            input_data['traffic_status_predicted'] = predictions
                            input_data['traffic_status_label'] = [status_labels[p] for p in predictions]
                            
                            if probabilities is not None:
                                input_data['prob_binh_thuong'] = probabilities[:, 0]
                                input_data['prob_un_tac_nhe'] = probabilities[:, 1]
                                input_data['prob_un_tac_nang'] = probabilities[:, 2]
                            
                            # Store results in session state
                            st.session_state.predictions = predictions
                            st.session_state.probabilities = probabilities
                            st.session_state.input_data = input_data
                            st.rerun()
            
            except Exception as e:
                st.error(f"❌ Lỗi đọc file: {str(e)}")

with col2:
    st.header("📊 Kết quả phân loại")
    
    # Display single prediction result
    if 'prediction' in st.session_state and model is not None:
        prediction = st.session_state.prediction
        probability = st.session_state.probability
        
        # Show result with color coding
        st.markdown("### Kết quả:")
        if prediction == 0:
            st.success(f"### {status_labels[prediction]}")
        elif prediction == 1:
            st.warning(f"### {status_labels[prediction]}")
        else:
            st.error(f"### {status_labels[prediction]}")
        
        # Show probabilities if available
        if probability is not None:
            st.markdown("### Xác suất dự đoán:")
            prob_data = pd.DataFrame({
                'Trạng thái': ['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'],
                'Xác suất': [f"{p*100:.2f}%" for p in probability]
            })
            st.dataframe(prob_data, use_container_width=True, hide_index=True)
            
            # Probability bar chart
            fig, ax = plt.subplots(figsize=(8, 4))
            colors_prob = ['green', 'orange', 'red']
            bars = ax.bar(prob_data['Trạng thái'], 
                         [p*100 for p in probability], 
                         color=colors_prob, alpha=0.7)
            ax.set_ylabel('Xác suất (%)')
            ax.set_title('Xác suất dự đoán cho từng trạng thái')
            ax.set_ylim(0, 100)
            
            # Add percentage labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom')
            
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Input data summary
        if 'input_data' in st.session_state:
            input_data = st.session_state.input_data
            st.markdown("### Thông tin đầu vào:")
            st.write(f"**Tốc độ:** {input_data['speed_kmh'].iloc[0]:.1f} km/h")
            st.write(f"**Mật độ:** {input_data['density_veh_per_km'].iloc[0]:.1f} xe/km")
    
    # Display batch prediction results
    elif 'predictions' in st.session_state and model is not None:
        input_data = st.session_state.input_data
        predictions = st.session_state.predictions
        
        # Summary statistics
        st.markdown("### Tổng quan kết quả:")
        summary = pd.DataFrame({
            'Trạng thái': ['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'],
            'Số lượng': [
                np.sum(predictions == 0),
                np.sum(predictions == 1),
                np.sum(predictions == 2)
            ]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)
        
        # Results table
        st.markdown("### Chi tiết kết quả:")
        display_cols = ['speed_kmh', 'density_veh_per_km', 'traffic_status_label']
        if 'prob_binh_thuong' in input_data.columns:
            display_cols.extend(['prob_binh_thuong', 'prob_un_tac_nhe', 'prob_un_tac_nang'])
        
        st.dataframe(input_data[display_cols], use_container_width=True)
        
        # Distribution chart
        fig, ax = plt.subplots(figsize=(10, 6))
        status_counts = [np.sum(predictions == i) for i in range(3)]
        colors_chart = ['green', 'orange', 'red']
        bars = ax.bar(['Bình thường', 'Ùn tắc nhẹ', 'Ùn tắc nặng'], 
                     status_counts, color=colors_chart, alpha=0.7)
        ax.set_ylabel('Số lượng')
        ax.set_title('Phân bố kết quả dự đoán')
        
        # Add count labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    else:
        st.info("👆 Vui lòng nhập dữ liệu và nhấn nút 'Phân loại' để xem kết quả.")

# Additional features section
st.markdown("---")
st.header("📈 Biểu đồ và Phân tích")

col3, col4 = st.columns(2)

with col3:
    st.subheader("📊 Scatter Plot")
    
    if 'input_data' in st.session_state:
        input_data = st.session_state.input_data
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot all points
        if 'predictions' in st.session_state:
            # Batch predictions - color by prediction
            predictions = st.session_state.predictions
            for status in [0, 1, 2]:
                mask = predictions == status
                if np.any(mask):
                    label = 'Bình thường' if status == 0 else 'Ùn tắc nhẹ' if status == 1 else 'Ùn tắc nặng'
                    color = 'green' if status == 0 else 'orange' if status == 1 else 'red'
                    ax.scatter(input_data.loc[mask, 'density_veh_per_km'], 
                              input_data.loc[mask, 'speed_kmh'],
                              c=color, alpha=0.6, s=50, label=label)
        else:
            # Single prediction
            prediction = st.session_state.prediction
            label = 'Bình thường' if prediction == 0 else 'Ùn tắc nhẹ' if prediction == 1 else 'Ùn tắc nặng'
            color = 'green' if prediction == 0 else 'orange' if prediction == 1 else 'red'
            ax.scatter(input_data['density_veh_per_km'], 
                      input_data['speed_kmh'],
                      c=color, alpha=0.6, s=100, marker='*', label=label)
        
        ax.set_xlabel('Mật độ xe (xe/km)', fontsize=12)
        ax.set_ylabel('Tốc độ (km/h)', fontsize=12)
        ax.set_title('Phân bố dữ liệu và kết quả dự đoán', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Nhập dữ liệu để xem biểu đồ.")

with col4:
    st.subheader("📋 Xuất kết quả")
    
    if 'input_data' in st.session_state and 'predictions' in st.session_state:
        input_data = st.session_state.input_data
        
        # Export to Excel
        if st.button("📥 Xuất ra Excel", use_container_width=True):
            export_results_to_excel(input_data.to_dict('list'), 
                                   save_path='report/prediction_results.xlsx')
            st.success("✅ Đã xuất kết quả ra Excel!")
            st.info(f"📁 File đã lưu tại: report/prediction_results.xlsx")
    
    elif 'prediction' in st.session_state:
        input_data = st.session_state.input_data
        prediction = st.session_state.prediction
        probability = st.session_state.probability
        
        # Export single result
        result_dict = {
            'speed_kmh': [input_data['speed_kmh'].iloc[0]],
            'density_veh_per_km': [input_data['density_veh_per_km'].iloc[0]],
            'traffic_status_predicted': [prediction],
            'traffic_status_label': [status_labels[prediction]]
        }
        
        if probability is not None:
            result_dict['prob_binh_thuong'] = [probability[0]]
            result_dict['prob_un_tac_nhe'] = [probability[1]]
            result_dict['prob_un_tac_nang'] = [probability[2]]
        
        if st.button("📥 Xuất ra Excel", use_container_width=True):
            export_results_to_excel(result_dict, 
                                   save_path='report/prediction_results.xlsx')
            st.success("✅ Đã xuất kết quả ra Excel!")
            st.info(f"📁 File đã lưu tại: report/prediction_results.xlsx")
    
    else:
        st.info("Chưa có kết quả để xuất.")

# Model information sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Thông tin mô hình")
st.sidebar.info(f"**Mô hình đang sử dụng:** {model_options[selected_model_name]}")

# Instructions
st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Hướng dẫn")
st.sidebar.markdown("""
1. Chọn mô hình từ dropdown
2. Nhập dữ liệu thủ công hoặc tải file CSV
3. Nhấn nút "Phân loại"
4. Xem kết quả và biểu đồ
5. Xuất kết quả ra Excel nếu cần
""")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Hệ thống Phân loại Tình trạng Giao thông | "
    "Phát triển bằng Python & Streamlit"
    "</div>",
    unsafe_allow_html=True
)

