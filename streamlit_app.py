import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from tensorflow import keras

st.set_page_config(
    page_title="Classificador Dry Bean Dataset",
    layout="wide"
)

#Caminhos dos arquivos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "melhor_modelo.keras")
SCALER_PATH  = os.path.join(BASE_DIR, "scaler_final.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

# Features que recebem transformação log1p antes do scaler
COLS_LOG = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
            "ConvexArea", "ShapeFactor4", "EquivDiameter"]

# Descrição das features
FEATURE_NAMES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]

# Valores padrão para os inputs - média dos valores do dataset para cada feature(antes do log1p e scaler)
DEFAULTS = {
    "Area":            53048.0,
    "Perimeter":       855.2834586,
    "MajorAxisLength": 320.1418673,
    "MinorAxisLength": 202.2707141,
    "AspectRation":    1.583241979,
    "Eccentricity":    0.0750894929,
    "ConvexArea":      53768.20021,
    "EquivDiameter":   253.0642199,
    "Extent":          0.749732787,
    "Solidity":        0.987142844,
    "roundness":       0.873281831,
    "Compactness":     0.799863682,
    "ShapeFactor1":    0.006563609,
    "ShapeFactor2":    0.001715947,
    "ShapeFactor3":    0.643590181,
    "ShapeFactor4":    0.995063312,
}

# Carrega o modelo, scaler e encoder
@st.cache_resource(show_spinner="Carregando modelo…")
def load_artifacts():
    missing = []
    for path, label in [(MODEL_PATH, "melhor_modelo.keras"),
                        (SCALER_PATH, "scaler_final.pkl"),
                        (ENCODER_PATH, "label_encoder.pkl")]:
        if not os.path.exists(path):
            missing.append(label)
    if missing:
        return None, None, None, missing

    model   = keras.models.load_model(MODEL_PATH)
    scaler  = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder, []


# Parte da interface
st.title("Classificador do Dry Bean Dataset")
# Descrição do modelo e pré-processamento usado
st.caption(
    "Modelo: Experimento F | MLP [128, 128, 64, 32] | Dropout [0.3, 0.2, 0.2, 0.2] | he_normal | class_weight | StandardScaler | log1p em 7 features"
)

model, scaler, encoder, missing = load_artifacts()

# Sidebar: valores de entrada (16 features)
st.sidebar.header("Features")

# Campo numérico para cada feature
feature_values = {}
for feature_name in FEATURE_NAMES:
    feature_values[feature_name] = st.sidebar.number_input(
        label=f"{feature_name}",
        value=float(DEFAULTS[feature_name]),
        format="%.5f",
    )

classify_btn = st.sidebar.button("Classificar", use_container_width=True)

# Predição (aplica o mesmo pré-processamento usado no treino)
if classify_btn:
    # Monta uma entrada com 1 linha, na mesma ordem das features do treino
    input_values = np.array([[feature_values[f] for f in FEATURE_NAMES]], dtype=float)
    input_df = pd.DataFrame(input_values, columns=FEATURE_NAMES)

    # Pré-processamento: log1p nas features mais assimétricas
    input_df[COLS_LOG] = np.log1p(input_df[COLS_LOG])

    # Normalização: usa o scaler já treinado
    input_scaled = scaler.transform(input_df)

    # Predição: probabilidades por classe (softmax)
    class_probabilities = model.predict(input_scaled, verbose=0)[0]
    predicted_class_index = int(np.argmax(class_probabilities))
    predicted_class_name = encoder.inverse_transform([predicted_class_index])[0]
    confidence_percent = float(class_probabilities[predicted_class_index]) * 100

    # Labels na ordem do encoder (para tabela/gráfico)
    class_labels = encoder.classes_

    # Coluna 1: para classe prevista e detalhes das probabilidades
    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric("Classe Prevista", predicted_class_name)
        st.metric("Confiança", f"{confidence_percent:.1f}%")

        st.markdown("### Detalhamento das Probabilidades")
        prob_df = pd.DataFrame({
            "Variedade": class_labels,
            "Probabilidade (%)": (class_probabilities * 100).round(6),
        }).sort_values("Probabilidade (%)", ascending=False).reset_index(drop=True)
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
        
    # Coluna 2: para gráfico de barras das probabilidades por classe
    with col2:
        st.subheader("Probabilidades por Classe")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        colors = ["#1a73e8" if label == predicted_class_name else "#d0d0d0" for label in class_labels]
        bar_patches = ax.barh(class_labels, class_probabilities * 100, color=colors)
        ax.set_xlabel("Probabilidade (%)")
        ax.set_xlim(0, 100)
        for bar, probability_percent in zip(bar_patches, class_probabilities * 100):
            ax.text(
                probability_percent + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{probability_percent:.1f}%",
                va="center",
                fontsize=9,
            )
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    