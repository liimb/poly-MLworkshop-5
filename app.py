"""
Streamlit-приложение: оценка риска задолженности клиента.

Запуск:
    pip install -r requirements.txt
    streamlit run app.py

Файлы рядом с app.py:
    model.joblib   - обученная модель (sklearn-Pipeline или любая модель с predict_proba)
    train_data.csv - (необязательно) исходный набор данных для страницы «О наборе данных»
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------- НАСТРОЙКИ ------------------------------------
MODEL_PATH = "model.joblib"          # путь к модели
DATASET_PATH = "train_data.csv"      # путь к исходному датасету (если есть)
TARGET_COLUMN = "target"             # имя целевой колонки в исходном датасете
POSITIVE_CLASS = 1                   # класс «просрочка / дефолт»

# Если у модели нет feature_names_in_ (не sklearn-Pipeline), впишите признаки вручную:
FALLBACK_FEATURES: list[str] = []

# Описание исходного набора данных - заполните под свой датасет
DATASET_INFO = {
    "Название": "Кредитный скоринг клиентов",
    "Источник": "Укажите источник (Kaggle / банк / внутренняя выгрузка)",
    "Описание": (
        "Набор данных содержит информацию о клиентах и факт возникновения "
        "задолженности. Используется для обучения модели оценки кредитного риска."
    ),
    "Целевая переменная": f"`{TARGET_COLUMN}` - 1: есть задолженность, 0: нет",
    "Период": "Укажите период наблюдений",
}

# Описание признаков (необязательно): {"имя_признака": "описание"}
FEATURE_DESCRIPTIONS: dict[str, str] = {}

# Пороги уровней риска (вероятность задолженности)
LOW_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.60

st.set_page_config(page_title="Риск задолженности", page_icon="📊", layout="wide")


# ----------------------------- ЗАГРУЗКА -------------------------------------
@st.cache_resource(show_spinner="Загрузка модели...")
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner="Загрузка датасета...")
def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def get_model_features(model) -> list[str]:
    """Сигнатура входа модели: список ожидаемых колонок."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    # Pipeline: пробуем взять у первого шага / последнего шага
    if hasattr(model, "steps"):
        for _, step in model.steps:
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    if hasattr(model, "get_booster"):  # xgboost sklearn API
        try:
            names = model.get_booster().feature_names
            if names:
                return list(names)
        except Exception:
            pass
    if hasattr(model, "feature_name_"):  # lightgbm
        return list(model.feature_name_)
    if hasattr(model, "feature_names_"):  # catboost
        return list(model.feature_names_)
    return FALLBACK_FEATURES


def read_uploaded(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except Exception:
            file.seek(0)
            return pd.read_csv(file, sep=";", decimal=",")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    if name.endswith(".json"):
        return pd.read_json(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    raise ValueError("Поддерживаются CSV, XLSX/XLS, JSON и Parquet.")


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(getattr(model, "classes_", [0, 1]))
        idx = classes.index(POSITIVE_CLASS) if POSITIVE_CLASS in classes else -1
        return proba[:, idx]
    if hasattr(model, "decision_function"):
        z = model.decision_function(X)
        return 1 / (1 + np.exp(-z))
    return np.asarray(model.predict(X), dtype=float)


def risk_level(p: float) -> str:
    if p < LOW_THRESHOLD:
        return "Низкий"
    if p < HIGH_THRESHOLD:
        return "Средний"
    return "Высокий"


def conclusion_text(p: float) -> str:
    level = risk_level(p)
    pct = f"{p:.1%}"
    if level == "Низкий":
        return (
            f"Вероятность задолженности — **{pct}**. Риск **низкий**: "
            "клиент, вероятнее всего, будет исполнять обязательства в срок. "
            "Рекомендуется стандартная процедура одобрения."
        )
    if level == "Средний":
        return (
            f"Вероятность задолженности — **{pct}**. Риск **средний**: "
            "рекомендуется дополнительная проверка (подтверждение дохода, "
            "анализ кредитной истории) или корректировка условий (лимит, ставка)."
        )
    return (
        f"Вероятность задолженности — **{pct}**. Риск **высокий**: "
        "велика вероятность просрочки. Рекомендуется отказ либо выдача "
        "на ужесточённых условиях (обеспечение, поручитель, сниженный лимит)."
    )


LEVEL_ICON = {"Низкий": "🟢", "Средний": "🟡", "Высокий": "🔴"}


# ----------------------------- СТРАНИЦА 1 -----------------------------------
def page_prediction():
    st.title("📊 Оценка риска задолженности")
    st.caption("Загрузите файл с данными клиента(ов) — модель рассчитает вероятность задолженности.")

    if not Path(MODEL_PATH).exists():
        st.error(f"Файл модели `{MODEL_PATH}` не найден. Положите его рядом с `app.py`.")
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"Не удалось загрузить модель: {e}")
        st.stop()

    features = get_model_features(model)
    if not features:
        st.error(
            "Не удалось определить признаки модели. Заполните `FALLBACK_FEATURES` в начале `app.py`."
        )
        st.stop()

    with st.expander("Ожидаемые признаки (сигнатура входа модели)", expanded=False):
        st.write(f"Всего признаков: **{len(features)}**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Признак": features,
                    "Описание": [FEATURE_DESCRIPTIONS.get(f, "") for f in features],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        # Шаблон для скачивания
        template = pd.DataFrame(columns=features)
        st.download_button(
            "Скачать пустой шаблон (CSV)",
            template.to_csv(index=False).encode("utf-8-sig"),
            file_name="template.csv",
            mime="text/csv",
        )

    file = st.file_uploader(
        "Файл с данными клиента", type=["csv", "xlsx", "xls", "json", "parquet"]
    )
    if file is None:
        st.info("Ожидается файл со столбцами, соответствующими признакам модели.")
        return

    try:
        df = read_uploaded(file)
    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}")
        return

    if df.empty:
        st.warning("Файл пуст.")
        return

    st.subheader("Загруженные данные")
    st.dataframe(df.head(50), use_container_width=True)

    # --- проверка сигнатуры
    missing = [c for c in features if c not in df.columns]
    extra = [c for c in df.columns if c not in features]
    if missing:
        st.error("В файле отсутствуют обязательные столбцы: " + ", ".join(f"`{c}`" for c in missing))
        return
    if extra:
        st.info("Лишние столбцы будут проигнорированы: " + ", ".join(f"`{c}`" for c in extra))

    X = df[features]

    # --- предсказание
    try:
        proba = predict_proba(model, X)
    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")
        st.caption("Проверьте типы данных и формат значений (категории, даты, числа).")
        return

    result = df.copy()
    result["Вероятность задолженности"] = proba
    result["Уровень риска"] = [risk_level(p) for p in proba]

    st.divider()
    st.subheader("Заключение")

    if len(df) == 1:
        p = float(proba[0])
        level = risk_level(p)
        c1, c2 = st.columns(2)
        c1.metric("Вероятность задолженности", f"{p:.1%}")
        c2.metric("Уровень риска", f"{LEVEL_ICON[level]} {level}")
        st.progress(min(max(p, 0.0), 1.0))
        {"Низкий": st.success, "Средний": st.warning, "Высокий": st.error}[level](
            conclusion_text(p)
        )
    else:
        counts = result["Уровень риска"].value_counts().reindex(
            ["Низкий", "Средний", "Высокий"], fill_value=0
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Клиентов", len(result))
        c2.metric("🟢 Низкий", int(counts["Низкий"]))
        c3.metric("🟡 Средний", int(counts["Средний"]))
        c4.metric("🔴 Высокий", int(counts["Высокий"]))
        st.write(f"Средняя вероятность задолженности: **{proba.mean():.1%}**")

        st.bar_chart(counts)
        st.dataframe(
            result.style.format({"Вероятность задолженности": "{:.1%}"}),
            use_container_width=True,
        )

        st.markdown("**Заключение по отдельному клиенту**")
        idx = st.number_input("Номер строки", 0, len(result) - 1, 0, step=1)
        p = float(proba[int(idx)])
        {"Низкий": st.success, "Средний": st.warning, "Высокий": st.error}[risk_level(p)](
            conclusion_text(p)
        )

    st.download_button(
        "Скачать результаты (CSV)",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="risk_predictions.csv",
        mime="text/csv",
    )
    st.caption(
        f"Пороги: низкий < {LOW_THRESHOLD:.0%}, средний < {HIGH_THRESHOLD:.0%}, высокий ≥ {HIGH_THRESHOLD:.0%}. "
        "Заключение носит рекомендательный характер и не заменяет решение кредитного специалиста."
    )


# ----------------------------- СТРАНИЦА 2 -----------------------------------
def page_dataset():
    st.title("📚 О наборе данных")

    for k, v in DATASET_INFO.items():
        st.markdown(f"**{k}:** {v}")

    st.divider()

    uploaded = st.file_uploader(
        "Загрузить исходный датасет для анализа (необязательно)", type=["csv"], key="ds_upload"
    )
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif Path(DATASET_PATH).exists():
        df = load_dataset(DATASET_PATH)
    else:
        st.info(
            f"Файл `{DATASET_PATH}` не найден. Положите исходный датасет рядом с `app.py` "
            "или загрузите его выше — тогда здесь появится статистика."
        )
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Строк", f"{len(df):,}".replace(",", " "))
    c2.metric("Столбцов", df.shape[1])
    c3.metric("Пропусков", f"{int(df.isna().sum().sum()):,}".replace(",", " "))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Выборка", "Признаки", "Статистика", "Целевая переменная"]
    )

    with tab1:
        st.dataframe(df.head(100), use_container_width=True)

    with tab2:
        info = pd.DataFrame(
            {
                "Признак": df.columns,
                "Тип": df.dtypes.astype(str).values,
                "Пропуски, %": (df.isna().mean() * 100).round(2).values,
                "Уникальных": df.nunique().values,
                "Описание": [FEATURE_DESCRIPTIONS.get(c, "") for c in df.columns],
            }
        )
        st.dataframe(info, use_container_width=True, hide_index=True)

    with tab3:
        num = df.select_dtypes(include="number")
        if not num.empty:
            st.markdown("**Числовые признаки**")
            st.dataframe(num.describe().T, use_container_width=True)
            col = st.selectbox("Распределение признака", num.columns)
            hist = np.histogram(num[col].dropna(), bins=30)
            st.bar_chart(pd.DataFrame({"count": hist[0]}, index=np.round(hist[1][:-1], 3)))
        cat = df.select_dtypes(exclude="number")
        if not cat.empty:
            st.markdown("**Категориальные признаки**")
            st.dataframe(cat.describe().T, use_container_width=True)

    with tab4:
        if TARGET_COLUMN in df.columns:
            vc = df[TARGET_COLUMN].value_counts()
            st.bar_chart(vc)
            st.dataframe(
                pd.DataFrame({"Количество": vc, "Доля": (vc / vc.sum()).round(4)}),
                use_container_width=True,
            )
            if len(vc) == 2:
                ratio = vc.max() / vc.min()
                if ratio > 3:
                    st.warning(f"Классы несбалансированы: соотношение ≈ {ratio:.1f} : 1.")
        else:
            st.info(f"Столбец `{TARGET_COLUMN}` не найден в датасете. Измените `TARGET_COLUMN` в `app.py`.")


# ----------------------------- НАВИГАЦИЯ ------------------------------------
page = st.sidebar.radio("Раздел", ["Прогноз риска", "О наборе данных"])
if page == "Прогноз риска":
    page_prediction()
else:
    page_dataset()
