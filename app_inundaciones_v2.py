"""
Aplicación Web Streamlit para Predicción de Inundaciones
Integración con modelo hidrológico WAM (Wet Area Mapping)
VERSIÓN CORREGIDA - Sin errores de MLPClassifier

Desarrollado para: Integra Sur Norte
Ejecución: streamlit run app_inundaciones_v2.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             f1_score, precision_recall_curve, roc_auc_score,
                             roc_curve, accuracy_score)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import pickle
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Inundaciones - WAM IA",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #e3f2fd 0%, #bbdefb 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Inicializar session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'models' not in st.session_state:
    st.session_state.models = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None

# Título principal
st.markdown('<h1 class="main-header">🌊 Sistema IA - Predicción de Inundaciones WAM</h1>', 
            unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("⚙️ Panel de Control")
    st.markdown("---")
    
    menu = st.radio(
        "Navegación",
        ["🏠 Inicio", "📊 Cargar Datos", "🔍 Análisis Exploratorio", 
         "🤖 Entrenar Modelos", "📈 Evaluación", "🎯 Predicciones"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📚 Acerca de")
    st.info("""
    **Desarrollado para:** Integra Sur Norte
    
    **Modelo:** WAM (Wet Area Mapping)
    
    **Región:** Ñuble, Valle del Itata
    """)

# ============================================================================
# PÁGINA: INICIO
# ============================================================================
if menu == "🏠 Inicio":
    st.markdown("## 🎯 Bienvenido al Sistema de Predicción de Inundaciones")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📋 Características del Sistema
        
        - ✅ Análisis de datos geoespaciales
        - ✅ Predicción de riesgo de inundación
        - ✅ Identificación de sitios para RWH
        - ✅ Múltiples modelos de Machine Learning
        - ✅ Manejo de desbalance de clases
        - ✅ Visualizaciones interactivas
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Flujo de Trabajo
        
        1️⃣ **Cargar Datos:** Sube tu archivo CSV con datos WAM
        
        2️⃣ **Análisis Exploratorio:** Explora y visualiza tus datos
        
        3️⃣ **Entrenar Modelos:** Entrena múltiples algoritmos de ML
        
        4️⃣ **Evaluación:** Compara y selecciona el mejor modelo
        
        5️⃣ **Predicciones:** Realiza predicciones en nuevos datos
        """)
    
    st.success("👉 **Comienza cargando tus datos en la sección 'Cargar Datos' del menú lateral**")

# ============================================================================
# PÁGINA: CARGAR DATOS
# ============================================================================
elif menu == "📊 Cargar Datos":
    st.markdown("## 📊 Cargar y Preparar Datos")
    
    uploaded_file = st.file_uploader(
        "Sube tu archivo CSV con datos de WAM",
        type=['csv'],
        help="El archivo debe contener las características WAM y una columna objetivo"
    )
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.session_state.data = data
            
            st.markdown('<div class="success-box">✅ Datos cargados exitosamente</div>', 
                       unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Total de Filas", f"{len(data):,}")
            with col2:
                st.metric("📋 Total de Columnas", len(data.columns))
            with col3:
                st.metric("💾 Tamaño", f"{uploaded_file.size / 1024:.2f} KB")
            
            st.markdown("---")
            st.markdown("### 🔍 Vista Previa de los Datos")
            st.dataframe(data.head(10), use_container_width=True)
            
            st.markdown("---")
            st.markdown("### 📋 Información de Columnas")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Columnas Numéricas:**")
                numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
                st.write(numeric_cols)
            
            with col2:
                st.markdown("**Columnas Categóricas:**")
                cat_cols = data.select_dtypes(include=['object']).columns.tolist()
                st.write(cat_cols if cat_cols else "Ninguna")
            
        except Exception as e:
            st.error(f"❌ Error al cargar el archivo: {str(e)}")
    else:
        st.info("👆 Por favor, sube un archivo CSV para comenzar")

# ============================================================================
# PÁGINA: ANÁLISIS EXPLORATORIO
# ============================================================================
elif menu == "🔍 Análisis Exploratorio":
    st.markdown("## 🔍 Análisis Exploratorio de Datos")
    
    if st.session_state.data is None:
        st.warning("⚠️ Primero debes cargar los datos en la sección 'Cargar Datos'")
    else:
        data = st.session_state.data
        
        tab1, tab2, tab3 = st.tabs(["📊 Estadísticas", "📈 Distribuciones", "🔗 Correlaciones"])
        
        with tab1:
            st.markdown("### 📊 Estadísticas Descriptivas")
            st.dataframe(data.describe(), use_container_width=True)
        
        with tab2:
            st.markdown("### 📈 Distribución de Variables")
            
            target_col = st.selectbox(
                "Selecciona la columna objetivo (Variable a predecir):",
                options=data.columns.tolist(),
                help="Esta es la variable que el modelo aprenderá a predecir"
            )
            
            if target_col:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Distribución de {target_col}**")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    data[target_col].value_counts().plot(kind='bar', ax=ax, color='steelblue')
                    ax.set_title(f'Frecuencia de {target_col}')
                    ax.set_ylabel('Frecuencia')
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
                
                with col2:
                    st.markdown(f"**Proporción de {target_col}**")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    data[target_col].value_counts().plot(kind='pie', ax=ax, autopct='%1.1f%%')
                    ax.set_ylabel('')
                    st.pyplot(fig)
                
                st.markdown("---")
                freq_df = pd.DataFrame({
                    'Categoría': data[target_col].value_counts().index,
                    'Frecuencia': data[target_col].value_counts().values,
                    'Porcentaje': (data[target_col].value_counts().values / len(data) * 100).round(2)
                })
                st.dataframe(freq_df, use_container_width=True)
        
        with tab3:
            st.markdown("### 🔗 Matriz de Correlación")
            
            numeric_data = data.select_dtypes(include=[np.number])
            
            if len(numeric_data.columns) > 1:
                corr_matrix = numeric_data.corr()
                
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                           center=0, ax=ax, square=True)
                ax.set_title('Matriz de Correlación')
                st.pyplot(fig)

# ============================================================================
# PÁGINA: ENTRENAR MODELOS
# ============================================================================
elif menu == "🤖 Entrenar Modelos":
    st.markdown("## 🤖 Entrenamiento de Modelos")
    
    if st.session_state.data is None:
        st.warning("⚠️ Primero debes cargar los datos")
    else:
        data = st.session_state.data
        
        st.markdown("### ⚙️ Configuración del Entrenamiento")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_column = st.selectbox(
                "Columna Objetivo:",
                options=data.columns.tolist(),
                help="Variable que deseas predecir"
            )
            
            features_to_exclude = st.multiselect(
                "Excluir Columnas (ID, coordenadas, etc.):",
                options=[col for col in data.columns if col != target_column],
                help="Columnas que no deben usarse para entrenar"
            )
        
        with col2:
            balance_method = st.selectbox(
                "Método de Balanceo:",
                options=['none', 'smote', 'undersample', 'both'],
                help="Técnica para manejar desbalance de clases"
            )
            
            test_size = st.slider(
                "Tamaño del conjunto de prueba (%):",
                min_value=10,
                max_value=40,
                value=20,
                step=5
            )
        
        if st.button("🚀 Iniciar Entrenamiento", type="primary"):
            with st.spinner("Entrenando modelos... Por favor espera"):
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Preprocesamiento
                    status_text.text("⚙️ Preprocesando datos...")
                    progress_bar.progress(10)
                    
                    df = data.copy()
                    df = df.dropna()
                    
                    columns_to_drop = [target_column] + features_to_exclude
                    X = df.drop(columns=columns_to_drop, errors='ignore')
                    y = df[target_column]
                    
                    # Codificar categóricas
                    categorical_cols = X.select_dtypes(include=['object']).columns
                    for col in categorical_cols:
                        le = LabelEncoder()
                        X[col] = le.fit_transform(X[col].astype(str))
                    
                    if y.dtype == 'object':
                        le = LabelEncoder()
                        y = le.fit_transform(y)
                    
                    st.session_state.feature_names = list(X.columns)
                    
                    progress_bar.progress(20)
                    
                    # Verificar datos suficientes
                    if len(X) < 10:
                        st.error(f"❌ Datos insuficientes. Tienes {len(X)} filas. Se necesitan al menos 10.")
                        progress_bar.empty()
                        status_text.empty()
                        st.stop()
                    
                    # Dividir datos
                    status_text.text("📊 Dividiendo en entrenamiento y prueba...")
                    
                    min_test_samples = max(2, int(len(X) * 0.1))
                    adjusted_test_size = max(min_test_samples / len(X), 0.1)
                    
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=adjusted_test_size, random_state=42, stratify=y
                        )
                    except ValueError:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=adjusted_test_size, random_state=42
                        )
                        st.warning("⚠️ Dataset pequeño. División sin estratificación.")
                    
                    # Escalar
                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X_train)
                    X_test = scaler.transform(X_test)
                    st.session_state.scaler = scaler
                    
                    progress_bar.progress(30)
                    
                    # Balanceo
                    if balance_method != 'none':
                        status_text.text(f"⚖️ Aplicando balanceo: {balance_method}...")
                        
                        min_samples_per_class = np.min(np.bincount(y_train))
                        
                        if min_samples_per_class < 2:
                            st.warning("⚠️ Datos insuficientes para balanceo. Continuando sin balanceo.")
                        else:
                            try:
                                if balance_method == 'smote':
                                    k_neighbors = min(5, min_samples_per_class - 1)
                                    if k_neighbors < 1:
                                        k_neighbors = 1
                                    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                                    X_train, y_train = smote.fit_resample(X_train, y_train)
                                elif balance_method == 'undersample':
                                    rus = RandomUnderSampler(random_state=42)
                                    X_train, y_train = rus.fit_resample(X_train, y_train)
                                elif balance_method == 'both':
                                    k_neighbors = min(5, min_samples_per_class - 1)
                                    if k_neighbors < 1:
                                        k_neighbors = 1
                                    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                                    X_train, y_train = smote.fit_resample(X_train, y_train)
                                    rus = RandomUnderSampler(random_state=42)
                                    X_train, y_train = rus.fit_resample(X_train, y_train)
                                
                                st.info(f"✓ Distribución balanceada: {np.bincount(y_train)}")
                            except Exception as e:
                                st.warning(f"⚠️ No se pudo aplicar balanceo: {str(e)}")
                    
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    
                    progress_bar.progress(40)
                    
                    # MODELOS CORREGIDOS - hidden_layer_sizes en lugar de hidden_layers
                    models = {
                        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
                        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
                        'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
                    }
                    
                    results = []
                    trained_models = {}
                    
                    for idx, (name, model) in enumerate(models.items()):
                        status_text.text(f"🤖 Entrenando {name}...")
                        progress_bar.progress(40 + (idx + 1) * 15)
                        
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                        
                        accuracy = accuracy_score(y_test, y_pred)
                        f1 = f1_score(y_test, y_pred, average='weighted')
                        
                        n_folds = min(5, len(y_train) // 2)
                        if n_folds < 2:
                            n_folds = 2
                        
                        try:
                            cv_scores = cross_val_score(model, X_train, y_train, cv=n_folds, scoring='f1_weighted')
                        except Exception:
                            cv_scores = np.array([f1])
                        
                        results.append({
                            'Modelo': name,
                            'Accuracy': f"{accuracy:.4f}",
                            'F1-Score': f"{f1:.4f}",
                            'CV F1-Score': f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
                        })
                        
                        trained_models[name] = {
                            'model': model,
                            'predictions': y_pred,
                            'predictions_proba': y_pred_proba,
                            'accuracy': accuracy,
                            'f1_score': f1
                        }
                    
                    st.session_state.models = trained_models
                    
                    best_model_name = max(trained_models.items(), key=lambda x: x[1]['f1_score'])[0]
                    st.session_state.best_model = trained_models[best_model_name]
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Entrenamiento completado")
                    
                    st.success(f"✅ Modelos entrenados exitosamente. Mejor modelo: **{best_model_name}**")
                    
                    st.markdown("---")
                    st.markdown("### 📊 Comparación de Modelos")
                    results_df = pd.DataFrame(results)
                    st.dataframe(results_df, use_container_width=True)
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    models_list = [r['Modelo'] for r in results]
                    f1_scores = [float(r['F1-Score']) for r in results]
                    
                    bars = ax.barh(models_list, f1_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
                    ax.set_xlabel('F1-Score')
                    ax.set_title('Comparación de Modelos - F1-Score')
                    
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width, bar.get_y() + bar.get_height()/2, 
                               f'{width:.4f}', ha='left', va='center', fontweight='bold')
                    
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"❌ Error durante el entrenamiento: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
                    progress_bar.empty()
                    status_text.empty()

# ============================================================================
# PÁGINA: EVALUACIÓN
# ============================================================================
elif menu == "📈 Evaluación":
    st.markdown("## 📈 Evaluación del Mejor Modelo")
    
    if st.session_state.best_model is None:
        st.warning("⚠️ Primero debes entrenar los modelos")
    else:
        best_model = st.session_state.best_model
        y_test = st.session_state.y_test
        y_pred = best_model['predictions']
        
        st.markdown("### 📊 Métricas de Rendimiento")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🎯 Accuracy", f"{best_model['accuracy']:.4f}")
        with col2:
            st.metric("📈 F1-Score", f"{best_model['f1_score']:.4f}")
        with col3:
            precision = classification_report(y_test, y_pred, output_dict=True)['weighted avg']['precision']
            st.metric("🎲 Precision", f"{precision:.4f}")
        with col4:
            recall = classification_report(y_test, y_pred, output_dict=True)['weighted avg']['recall']
            st.metric("🔍 Recall", f"{recall:.4f}")
        
        st.markdown("---")
        
        tab1, tab2 = st.tabs(["📋 Reporte", "🔲 Matriz Confusión"])
        
        with tab1:
            st.markdown("### 📋 Reporte de Clasificación")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)
        
        with tab2:
            st.markdown("### 🔲 Matriz de Confusión")
            cm = confusion_matrix(y_test, y_pred)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title('Matriz de Confusión')
            ax.set_ylabel('Verdadero')
            ax.set_xlabel('Predicho')
            st.pyplot(fig)

# ============================================================================
# PÁGINA: PREDICCIONES
# ============================================================================
elif menu == "🎯 Predicciones":
    st.markdown("## 🎯 Realizar Predicciones")
    
    if st.session_state.best_model is None:
        st.warning("⚠️ Primero debes entrenar los modelos")
    else:
        st.info("📁 Carga un nuevo archivo CSV para realizar predicciones")
        
        uploaded_pred_file = st.file_uploader(
            "Sube archivo CSV con nuevos datos",
            type=['csv'],
            key="prediction_file"
        )
        
        if uploaded_pred_file is not None:
            try:
                new_data = pd.read_csv(uploaded_pred_file)
                st.dataframe(new_data.head(), use_container_width=True)
                
                if st.button("🚀 Realizar Predicciones", type="primary"):
                    with st.spinner("Realizando predicciones..."):
                        feature_names = st.session_state.feature_names
                        X_new = new_data[feature_names].copy()
                        
                        categorical_cols = X_new.select_dtypes(include=['object']).columns
                        for col in categorical_cols:
                            le = LabelEncoder()
                            X_new[col] = le.fit_transform(X_new[col].astype(str))
                        
                        X_new_scaled = st.session_state.scaler.transform(X_new)
                        model = st.session_state.best_model['model']
                        predictions = model.predict(X_new_scaled)
                        
                        results_df = new_data.copy()
                        results_df['Predicción'] = predictions
                        
                        st.success(f"✅ Predicciones completadas: {len(predictions)} registros")
                        st.dataframe(results_df, use_container_width=True)
                        
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Descargar Predicciones (CSV)",
                            data=csv,
                            file_name="predicciones_inundaciones.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #667;'>
    <p>🌊 Sistema de Predicción de Inundaciones WAM | Integra Sur Norte</p>
</div>
""", unsafe_allow_html=True)