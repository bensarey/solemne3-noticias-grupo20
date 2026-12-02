import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

st.set_page_config(
    page_title="Popularidad de Noticias Online — Grupo 20",
    page_icon="📰",
    layout="wide"
)

CANAL_A_COL = {
    "Lifestyle": "data_channel_is_lifestyle",
    "Entertainment": "data_channel_is_entertainment",
    "Business": "data_channel_is_bus",
    "Social Media": "data_channel_is_socmed",
    "Tech": "data_channel_is_tech",
    "World": "data_channel_is_world",
    "Sin canal": None
}

DIA_A_COL = {
    "Lunes": "weekday_is_monday",
    "Martes": "weekday_is_tuesday",
    "Miércoles": "weekday_is_wednesday",
    "Jueves": "weekday_is_thursday",
    "Viernes": "weekday_is_friday",
    "Sábado": "weekday_is_saturday",
    "Domingo": "weekday_is_sunday"
}


class ModeloCompatible:
    def __init__(self, pipeline):
        self.stats = np.asarray(pipeline.named_steps["imputer"].statistics_, dtype=np.float64)
        self.rf = pipeline.named_steps["model"]

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float64).copy()
        nan_mask = np.isnan(X_arr)
        if nan_mask.any():
            X_arr[nan_mask] = self.stats[np.where(nan_mask)[1]]
        return self.rf.predict_proba(X_arr)


@st.cache_resource
def cargar_modelo(ruta_modelo):
    return ModeloCompatible(joblib.load(ruta_modelo))


@st.cache_data
def cargar_datos(ruta_csv, ruta_json, ruta_ejemplo):
    df_dash = pd.read_csv(ruta_csv)
    with open(ruta_json, "r", encoding="utf-8") as f:
        resumen = json.load(f)
    df_ej = pd.read_csv(ruta_ejemplo) if Path(ruta_ejemplo).exists() else None
    return df_dash, resumen, df_ej


def preparar_para_modelo(df_raw, columnas_modelo):
    d = df_raw.copy()
    d.columns = d.columns.str.strip()
    if "kw_min_min" in d.columns:
        d["kw_min_min"] = d["kw_min_min"].replace(-1, np.nan)
    d["multimedia_por_100_palabras"] = (d["num_imgs"] + d["num_videos"]) / (d["n_tokens_content"] / 100.0)
    d["intensidad_emocional_titulo"] = d["title_sentiment_polarity"].abs() * d["title_subjectivity"]
    d["ratio_enlaces_internos"] = d["num_self_hrefs"] / (d["num_hrefs"] + 1.0)
    return d[columnas_modelo]


def validar_formulario(valores):
    errores = []
    if valores["n_tokens_title"] <= 0:
        errores.append("Palabras en el título debe ser mayor que 0. Ingresa un número entero positivo (ej. 10).")
    if valores["n_tokens_content"] <= 0:
        errores.append("Palabras en el contenido debe ser mayor que 0. Ingresa la extensión real del artículo (ej. 450).")
    if valores["num_hrefs"] < 0:
        errores.append("Enlaces totales no puede ser negativo. Corrige a 0 o un valor positivo.")
    if valores["num_self_hrefs"] < 0:
        errores.append("Enlaces internos no puede ser negativo. Corrige a 0 o un valor positivo.")
    if valores["num_self_hrefs"] > valores["num_hrefs"]:
        errores.append("Enlaces internos no puede superar a Enlaces totales. Reduce los enlaces internos o aumenta los totales.")
    if valores["num_imgs"] < 0:
        errores.append("Cantidad de imágenes no puede ser negativa. Corrige a 0 o un valor positivo.")
    if valores["num_videos"] < 0:
        errores.append("Cantidad de videos no puede ser negativa. Corrige a 0 o un valor positivo.")
    if not (0.0 <= valores["title_subjectivity"] <= 1.0):
        errores.append("Subjetividad del título debe estar entre 0.0 y 1.0.")
    if not (-1.0 <= valores["title_sentiment_polarity"] <= 1.0):
        errores.append("Polaridad del título debe estar entre -1.0 y 1.0.")
    if not (0.0 <= valores["global_subjectivity"] <= 1.0):
        errores.append("Subjetividad global debe estar entre 0.0 y 1.0.")
    if not (-1.0 <= valores["global_sentiment_polarity"] <= 1.0):
        errores.append("Polaridad global debe estar entre -1.0 y 1.0.")
    if valores["kw_avg_avg"] < 0:
        errores.append("Promedio histórico de shares de palabras clave no puede ser negativo. Ingresa un valor >= 0.")
    return errores


def validar_csv(df_subido, columnas_raw):
    errores = []
    df_limpio = df_subido.copy()
    df_limpio.columns = df_limpio.columns.str.strip()

    if df_limpio.empty:
        return ["El archivo CSV está vacío. Carga un archivo con al menos una fila de datos."], df_limpio

    faltantes = [c for c in columnas_raw if c not in df_limpio.columns]
    if faltantes:
        muestra_falt = ", ".join(faltantes[:8])
        extra = f" (y {len(faltantes) - 8} más)" if len(faltantes) > 8 else ""
        errores.append(f"Faltan columnas requeridas: {muestra_falt}{extra}. Descarga la plantilla CSV de ejemplo.")
        return errores, df_limpio

    df_limpio = df_limpio[columnas_raw].copy()

    for col in columnas_raw:
        convertida = pd.to_numeric(df_limpio[col], errors="coerce")
        n_no_num = int(convertida.isna().sum() - df_limpio[col].isna().sum())
        if n_no_num > 0:
            errores.append(f"La columna '{col}' tiene {n_no_num} valor(es) no numérico(s). Reemplaza textos por números.")
        df_limpio[col] = convertida

    cols_obligatorias = [c for c in columnas_raw if c != "kw_min_min"]
    cols_nulas = df_limpio[cols_obligatorias].columns[df_limpio[cols_obligatorias].isna().any()].tolist()
    if cols_nulas:
        errores.append(f"Existen celdas vacías o faltantes en: {', '.join(cols_nulas[:6])}. Completa todos los campos.")

    if not errores:
        if (df_limpio["n_tokens_content"] <= 0).any():
            errores.append("Hay filas con 'n_tokens_content' <= 0. Todo artículo debe tener al menos 1 palabra.")
        if (df_limpio["n_tokens_title"] <= 0).any():
            errores.append("Hay filas con 'n_tokens_title' <= 0. El título debe tener al menos 1 palabra.")
        if ((df_limpio["n_unique_tokens"] < 0) | (df_limpio["n_unique_tokens"] > 1)).any():
            errores.append("'n_unique_tokens' debe estar en el rango [0, 1]. Corrige los valores fuera de rango.")
        for col_pos in ["num_hrefs", "num_self_hrefs", "num_imgs", "num_videos"]:
            if (df_limpio[col_pos] < 0).any():
                errores.append(f"La columna '{col_pos}' contiene valores negativos. Corrige a valores >= 0.")
        if (df_limpio["num_self_hrefs"] > df_limpio["num_hrefs"]).any():
            errores.append("Hay filas donde 'num_self_hrefs' supera a 'num_hrefs'. Los enlaces internos no pueden exceder los totales.")

    return errores, df_limpio


def figura_matriz_confusion(cm, titulo):
    etiquetas_x = ["Pred: No Popular (0)", "Pred: Popular (1)"]
    etiquetas_y = ["Real: No Popular (0)", "Real: Popular (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=etiquetas_x,
            y=etiquetas_y,
            text=cm,
            texttemplate="%{text:,}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=True,
            colorbar={"title": "Artículos"}
        )
    )
    fig.update_layout(
        title=titulo,
        xaxis_title="Clase predicha",
        yaxis_title="Clase real",
        yaxis={"autorange": "reversed"},
        height=420,
        margin={"l": 40, "r": 20, "t": 60, "b": 40}
    )
    return fig


try:
    modelo = cargar_modelo("modelo_pipeline.joblib")
    df_dash, resumen, df_ejemplo = cargar_datos(
        "datos_dashboard.csv",
        "resumen_modelo.json",
        "ejemplo_nuevos_registros.csv"
    )
except Exception as e:
    st.error(
        f"No se pudieron cargar los archivos del modelo o datos ({e}). "
        "Verifica que 'modelo_pipeline.joblib', 'datos_dashboard.csv' y 'resumen_modelo.json' estén en la raíz del proyecto."
    )
    st.stop()

st.title("Predicción de Popularidad en Noticias Online")
st.caption(
    f"Grupo {resumen.get('seed_grupo', 20)} | Introducción a la Ciencia de Datos (USS) | "
    "Integrantes: Alonso González, Enzo Morello, Sebastián Reyes, Benjamín Sáez y Bastián Salas"
)

canal_top = (
    df_dash.groupby("canal")["y_real"].mean().sort_values(ascending=False) * 100
)
mejor_canal = canal_top.index[0]
tasa_mejor_canal = canal_top.iloc[0]
peor_canal = canal_top.index[-1]
tasa_peor_canal = canal_top.iloc[-1]
top_var = list(resumen["top15_importancias"].keys())[0]

with st.container(border=True):
    col_ctx, col_hal = st.columns([1.2, 1.0])
    with col_ctx:
        st.markdown("**Contexto y decisión editorial**")
        st.write(
            "Dirigido al **Editor jefe de contenidos digitales** de un medio online. "
            "Permite estimar antes de publicar si un borrador alcanzará alta popularidad "
            "(>= 1.400 compartidos) para decidir qué notas priorizar en portada y promoción en redes sociales."
        )
        st.caption(
            "Fuente de datos: Online News Popularity — UCI Machine Learning Repository "
            "(ID 332, DOI: 10.24432/C5NS3V, artículos reales de Mashable 2013–2015). Muestra estratificada 80%, semilla 20."
        )
    with col_hal:
        st.markdown("**Hallazgo principal e implicación**")
        st.info(
            f"La variable con mayor peso predictivo es `{top_var}` y el canal **{mejor_canal}** "
            f"registra la mayor tasa real de popularidad ({tasa_mejor_canal:.1f}% frente a {tasa_peor_canal:.1f}% en **{peor_canal}**). "
            "Implicación: concentrar el presupuesto de promoción pagada en artículos con probabilidad >= 0.55 y palabras clave de alto historial mejora el retorno editorial."
        )

tab_res, tab_exp, tab_pred = st.tabs([
    "1. Resultados del Modelo",
    "2. Exploración Interactiva",
    "3. Evaluar Nuevo Artículo"
])

with tab_res:
    st.subheader("Evaluación sobre el conjunto de prueba reservado")
    m_el = resumen["metricas_elegido"]
    m_ba = resumen["metricas_base"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("F1-score (Popular)", f"{m_el['F1_Popular']:.4f}", f"{m_el['F1_Popular'] - m_ba['F1_Popular']:+.4f} vs base")
    k2.metric("Recall (Popular)", f"{m_el['Recall_Popular']:.4f}", f"{m_el['Recall_Popular'] - m_ba['Recall_Popular']:+.4f} vs base")
    k3.metric("Precisión (Popular)", f"{m_el['Precision_Popular']:.4f}", f"{m_el['Precision_Popular'] - m_ba['Precision_Popular']:+.4f} vs base")
    k4.metric("ROC-AUC", f"{m_el['ROC_AUC']:.4f}", f"{m_el['ROC_AUC'] - m_ba['ROC_AUC']:+.4f} vs base")
    k5.metric("Exactitud (Accuracy)", f"{m_el['Accuracy']:.4f}", f"{m_el['Accuracy'] - m_ba['Accuracy']:+.4f} vs base")

    df_comp = pd.DataFrame([m_ba, m_el])
    st.markdown("**Comparación Línea Base vs. Modelo Elegido (mismas condiciones de prueba)**")
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        cm_test = np.array(resumen["matriz_confusion"])
        fig_cm = figura_matriz_confusion(cm_test, "Matriz de confusión — Random Forest ajustado (Test)")
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            "Interpretación: muestra los aciertos y errores en artículos nunca vistos durante el entrenamiento. "
            "Los falsos negativos corresponden a artículos virales no priorizados; los falsos positivos, a notas promovidas con menor alcance."
        )

    with c_right:
        imp_df = pd.DataFrame({
            "Variable": list(resumen["top15_importancias"].keys()),
            "Importancia_Gini": list(resumen["top15_importancias"].values())
        }).sort_values("Importancia_Gini", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Importancia_Gini",
            y="Variable",
            orientation="h",
            title="Top 15 variables más influyentes (Importancia Gini)",
            labels={"Importancia_Gini": "Importancia relativa (Gini)", "Variable": "Atributo"},
            color="Importancia_Gini",
            color_continuous_scale="Teal"
        )
        fig_imp.update_layout(height=420, coloraxis_showscale=False, margin={"l": 20, "r": 20, "t": 60, "b": 40})
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Interpretación: dominan las métricas históricas de palabras clave y referencias previas, "
            "complementadas por variables editoriales y de sentimiento."
        )

    with st.expander("Limitaciones clave del modelo y los datos", expanded=True):
        st.markdown(
            "- **Antigüedad del dataset (2013–2015):** los algoritmos actuales de redes sociales difieren de los vigentes cuando se recolectó Mashable.\n"
            "- **Factores externos no observados:** noticias de último minuto, menciones de celebridades o inversión publicitaria externa no figuran en los datos.\n"
            "- **Dependencia de métricas históricas (`kw_avg_avg`):** en un medio recién creado sin historial de palabras clave, el desempeño puede disminuir."
        )

with tab_exp:
    st.subheader("Exploración de segmentos editoriales y umbral de decisión")
    st.write(
        "Ajusta los filtros de **canal**, **día de publicación** y el **umbral de probabilidad** "
        "para analizar cómo cambian la cobertura de artículos virales y los indicadores operativos."
    )

    canales_disp = sorted(df_dash["canal"].unique().tolist())
    orden_dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    dias_disp = [d for d in orden_dias if d in df_dash["dia_semana"].unique()]

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.0])
    with ctrl1:
        canales_sel = st.multiselect(
            "Control 1 — Filtrar por canal editorial",
            options=canales_disp,
            default=canales_disp
        )
    with ctrl2:
        dias_sel = st.multiselect(
            "Control 2 — Filtrar por día de publicación",
            options=dias_disp,
            default=dias_disp
        )
    with ctrl3:
        umbral = st.slider(
            "Control 3 — Umbral de probabilidad para promover",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.05
        )

    df_filt = df_dash[
        (df_dash["canal"].isin(canales_sel)) &
        (df_dash["dia_semana"].isin(dias_sel))
    ].copy()

    if df_filt.empty:
        st.warning("No hay artículos que coincidan con los filtros seleccionados. Selecciona al menos un canal y un día.")
    else:
        df_filt["pred_umbral"] = (df_filt["prob_popular"] >= umbral).astype(int)
        y_r = df_filt["y_real"]
        y_p = df_filt["pred_umbral"]

        f1_f = f1_score(y_r, y_p, zero_division=0)
        rec_f = recall_score(y_r, y_p, zero_division=0)
        pre_f = precision_score(y_r, y_p, zero_division=0)
        tasa_real_f = y_r.mean() * 100
        tasa_prom_f = y_p.mean() * 100

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Artículos en segmento", f"{len(df_filt):,}")
        e2.metric("Popularidad real (%)", f"{tasa_real_f:.1f}%")
        e3.metric("Recomendados portada (%)", f"{tasa_prom_f:.1f}%")
        e4.metric("Precisión en segmento", f"{pre_f:.4f}")
        e5.metric("Recall / F1 en segmento", f"{rec_f:.3f} / {f1_f:.3f}")

        g1, g2 = st.columns(2)
        with g1:
            resumen_canal = (
                df_filt.groupby("canal")
                .agg(
                    Real_pct=("y_real", lambda s: s.mean() * 100),
                    Promovido_pct=("pred_umbral", lambda s: s.mean() * 100)
                )
                .reset_index()
                .melt(id_vars="canal", var_name="Tipo", value_name="Porcentaje")
            )
            resumen_canal["Tipo"] = resumen_canal["Tipo"].replace({
                "Real_pct": "Popularidad real (%)",
                "Promovido_pct": f"Promovidos (umbral >= {umbral:.2f})"
            })
            fig_can = px.bar(
                resumen_canal,
                x="canal",
                y="Porcentaje",
                color="Tipo",
                barmode="group",
                title="Popularidad real vs. artículos promovidos por canal",
                labels={"canal": "Canal editorial", "Porcentaje": "Artículos (%)"},
                color_discrete_sequence=["#2b5c8f", "#2b8a78"]
            )
            fig_can.update_layout(yaxis_range=[0, 100], height=400)
            st.plotly_chart(fig_can, use_container_width=True)

        with g2:
            df_filt["Clase_Real"] = df_filt["y_real"].map({0: "No Popular (<1400)", 1: "Popular (>=1400)"})
            fig_prob = px.histogram(
                df_filt,
                x="prob_popular",
                color="Clase_Real",
                nbins=30,
                barmode="overlay",
                opacity=0.65,
                title="Distribución de probabilidad estimada y umbral editorial",
                labels={"prob_popular": "Probabilidad predicha de ser Popular", "count": "Cantidad de artículos"},
                color_discrete_map={"No Popular (<1400)": "#c0392b", "Popular (>=1400)": "#2b8a78"}
            )
            fig_prob.add_vline(
                x=umbral,
                line_dash="dash",
                line_color="black",
                annotation_text=f"Umbral {umbral:.2f}"
            )
            fig_prob.update_layout(height=400)
            st.plotly_chart(fig_prob, use_container_width=True)

        cm_seg = confusion_matrix(y_r, y_p, labels=[0, 1])
        fig_cm_seg = figura_matriz_confusion(
            cm_seg,
            f"Matriz de confusión en el segmento filtrado (umbral = {umbral:.2f})"
        )
        st.plotly_chart(fig_cm_seg, use_container_width=True)

with tab_pred:
    st.subheader("Evaluación de nuevos artículos antes de publicar")
    modo = st.radio(
        "Selecciona cómo ingresar el registro:",
        ["Formulario interactivo (un artículo)", "Carga de archivo CSV (uno o varios artículos)"],
        horizontal=True
    )

    if modo == "Formulario interactivo (un artículo)":
        st.write(
            "Completa las características del borrador. Las variables secundarias no solicitadas "
            "se completan automáticamente con la mediana del conjunto de entrenamiento."
        )
        med = resumen["medianas_raw"]

        with st.form("form_nuevo_articulo"):
            f1, f2, f3 = st.columns(3)
            with f1:
                canal_in = st.selectbox("Canal editorial", list(CANAL_A_COL.keys()), index=4)
                dia_in = st.selectbox("Día de publicación", list(DIA_A_COL.keys()), index=1)
                n_tokens_title = st.number_input("Palabras en el título", value=int(med["n_tokens_title"]), step=1)
                n_tokens_content = st.number_input("Palabras en el contenido", value=int(med["n_tokens_content"]), step=10)
            with f2:
                num_hrefs = st.number_input("Enlaces totales (num_hrefs)", value=int(med["num_hrefs"]), step=1)
                num_self_hrefs = st.number_input("Enlaces internos (num_self_hrefs)", value=int(med["num_self_hrefs"]), step=1)
                num_imgs = st.number_input("Cantidad de imágenes (num_imgs)", value=int(med["num_imgs"]), step=1)
                num_videos = st.number_input("Cantidad de videos (num_videos)", value=int(med["num_videos"]), step=1)
            with f3:
                title_subjectivity = st.number_input("Subjetividad del título [0 a 1]", value=round(float(med["title_subjectivity"]), 3), step=0.05)
                title_sentiment_polarity = st.number_input("Polaridad del título [-1 a 1]", value=round(float(med["title_sentiment_polarity"]), 3), step=0.05)
                global_subjectivity = st.number_input("Subjetividad global [0 a 1]", value=round(float(med["global_subjectivity"]), 3), step=0.05)
                global_sentiment_polarity = st.number_input("Polaridad global [-1 a 1]", value=round(float(med["global_sentiment_polarity"]), 3), step=0.05)
                kw_avg_avg = st.number_input("Promedio histórico shares palabras clave (kw_avg_avg)", value=round(float(med["kw_avg_avg"]), 1), step=100.0)

            umbral_form = st.slider("Umbral de decisión para clasificación", 0.20, 0.80, 0.50, 0.05)
            enviado = st.form_submit_button("Predecir popularidad", type="primary")

        if enviado:
            valores_in = {
                "n_tokens_title": n_tokens_title,
                "n_tokens_content": n_tokens_content,
                "num_hrefs": num_hrefs,
                "num_self_hrefs": num_self_hrefs,
                "num_imgs": num_imgs,
                "num_videos": num_videos,
                "title_subjectivity": title_subjectivity,
                "title_sentiment_polarity": title_sentiment_polarity,
                "global_subjectivity": global_subjectivity,
                "global_sentiment_polarity": global_sentiment_polarity,
                "kw_avg_avg": kw_avg_avg
            }
            errores_form = validar_formulario(valores_in)
            if errores_form:
                st.error("Se detectaron datos inválidos. Corrige lo siguiente antes de predecir:")
                for err in errores_form:
                    st.markdown(f"- {err}")
            else:
                fila = dict(med)
                for col_c in CANAL_A_COL.values():
                    if col_c is not None and col_c in fila:
                        fila[col_c] = 0.0
                if CANAL_A_COL[canal_in] is not None:
                    fila[CANAL_A_COL[canal_in]] = 1.0

                for col_d in DIA_A_COL.values():
                    if col_d in fila:
                        fila[col_d] = 0.0
                fila[DIA_A_COL[dia_in]] = 1.0
                fila["is_weekend"] = 1.0 if dia_in in ["Sábado", "Domingo"] else 0.0

                for k, v in valores_in.items():
                    fila[k] = float(v)

                df_nuevo = pd.DataFrame([fila])
                X_nuevo = preparar_para_modelo(df_nuevo, resumen["columnas_modelo"])
                prob = float(modelo.predict_proba(X_nuevo)[0, 1])
                pred = int(prob >= umbral_form)

                r1, r2, r3 = st.columns(3)
                etiqueta = "POPULAR (>= 1.400 shares)" if pred == 1 else "NO POPULAR (< 1.400 shares)"
                r1.metric("Clase predicha", etiqueta)
                r2.metric("Probabilidad de alta popularidad", f"{prob * 100:.1f}%")
                r3.metric("Densidad multimedia (c/100 pal.)", f"{X_nuevo['multimedia_por_100_palabras'].iloc[0]:.2f}")

                if pred == 1:
                    st.success(
                        f"Recomendación editorial: priorizar en portada y pauta en redes sociales "
                        f"(probabilidad {prob * 100:.1f}% >= umbral {umbral_form * 100:.0f}%)."
                    )
                else:
                    st.warning(
                        f"Recomendación editorial: publicar en flujo regular o revisar titular y elementos multimedia "
                        f"antes de invertir en promoción (probabilidad {prob * 100:.1f}% < umbral {umbral_form * 100:.0f}%)."
                    )

    else:
        st.write(
            "Carga un archivo CSV con las 58 columnas predictoras originales del dataset "
            "(sin `url`, `timedelta` ni `shares`). El sistema calcula automáticamente las 3 variables derivadas."
        )
        if df_ejemplo is not None:
            st.download_button(
                label="Descargar plantilla CSV de ejemplo (5 artículos)",
                data=df_ejemplo.to_csv(index=False).encode("utf-8"),
                file_name="ejemplo_nuevos_registros.csv",
                mime="text/csv"
            )

        archivo = st.file_uploader("Sube tu archivo CSV", type=["csv"])
        umbral_csv = st.slider("Umbral de decisión para el lote CSV", 0.20, 0.80, 0.50, 0.05)

        if archivo is not None:
            try:
                df_sub = pd.read_csv(archivo)
            except Exception as e:
                st.error(
                    f"No se pudo leer el archivo CSV ({e}). "
                    "Verifica que sea un CSV válido separado por comas y codificado en UTF-8."
                )
            else:
                errores_csv, df_val = validar_csv(df_sub, resumen["columnas_raw"])
                if errores_csv:
                    st.error("El archivo CSV contiene errores de formato o contenido:")
                    for err in errores_csv:
                        st.markdown(f"- {err}")
                else:
                    X_lote = preparar_para_modelo(df_val, resumen["columnas_modelo"])
                    probs = modelo.predict_proba(X_lote)[:, 1]
                    preds = (probs >= umbral_csv).astype(int)

                    df_salida = pd.DataFrame({
                        "Registro": range(1, len(df_val) + 1),
                        "Probabilidad_Popular_%": np.round(probs * 100, 2),
                        "Clase_Predicha": np.where(preds == 1, "Popular (>=1400)", "No Popular (<1400)"),
                        "Accion_Editorial": np.where(preds == 1, "Priorizar en portada/redes", "Publicación regular")
                    })

                    c1, c2 = st.columns(2)
                    c1.metric("Artículos procesados", len(df_salida))
                    c2.metric("Clasificados como Popular", f"{int(preds.sum())} ({preds.mean() * 100:.1f}%)")
                    st.dataframe(df_salida, use_container_width=True, hide_index=True)
                    st.download_button(
                        label="Descargar resultados en CSV",
                        data=df_salida.to_csv(index=False).encode("utf-8"),
                        file_name="predicciones_articulos.csv",
                        mime="text/csv"
                    )
