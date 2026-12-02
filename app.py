
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Breast Cancer Survival Analysis",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# COLOUR PALETTE
# =========================================================

COLORS = {
    "pink": "#F6DCE8",
    "blue": "#DCECF8",
    "lavender": "#E6E0F5",
    "sage": "#DDEFE5",
    "peach": "#F9E8C9",
    "slate": "#344767",
    "pink_dark": "#D995B5",
    "blue_dark": "#8CB8D9",
    "lavender_dark": "#A99ACD",
    "sage_dark": "#91B99A",
    "peach_dark": "#E5BB80",
    "background": "#FAF9FC",
    "white": "#FFFFFF",
    "muted": "#778399"
}

CHART_COLORS = [
    COLORS["pink_dark"],
    COLORS["blue_dark"],
    COLORS["lavender_dark"],
    COLORS["sage_dark"],
    COLORS["peach_dark"],
    COLORS["slate"]
]

# =========================================================
# LOAD MODEL ARTIFACTS
# =========================================================

@st.cache_resource
def load_artifacts():
    return joblib.load("breast_cancer_artifacts.pkl")


artifacts = load_artifacts()

models = artifacts["models"]
target_encoder = artifacts["target_encoder"]
feature_encoders = artifacts["feature_encoders"]
scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {COLORS["background"]};
    color: {COLORS["slate"]};
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}}

/* SIDEBAR */

[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,
        {COLORS["pink"]} 0%,
        {COLORS["blue"]} 55%,
        {COLORS["lavender"]} 100%
    );
    border-right: 1px solid #E9DFEB;
}}

[data-testid="stSidebar"] h2 {{
    color: {COLORS["slate"]};
}}

/* HEADINGS */

h1, h2, h3 {{
    color: {COLORS["slate"]} !important;
    font-weight: 700 !important;
}}

p, label {{
    color: #53627B;
}}

/* HERO HEADER */

.hero {{
    background: linear-gradient(
        110deg,
        {COLORS["pink"]},
        {COLORS["blue"]},
        {COLORS["lavender"]}
    );
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #E8DFEA;
    margin-bottom: 25px;
}}

.hero-title {{
    color: {COLORS["slate"]};
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
}}

.hero-subtitle {{
    color: #65748B;
    font-size: 15px;
    margin-bottom: 0;
}}

/* SECTION LABELS */

.section-heading {{
    color: {COLORS["slate"]};
    font-size: 18px;
    font-weight: 750;
    margin-top: 12px;
    margin-bottom: 12px;
}}

/* METRIC CARDS */

.info-card {{
    background: {COLORS["white"]};
    border: 1px solid #EAE4ED;
    border-radius: 15px;
    padding: 19px;
    min-height: 112px;
    box-shadow: 0 3px 12px rgba(65, 75, 100, 0.04);
}}

.card-label {{
    color: {COLORS["muted"]};
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
}}

.card-value {{
    color: {COLORS["slate"]};
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}}

.card-note {{
    color: #8993A5;
    font-size: 12px;
    margin-top: 4px;
}}

/* FORM */

[data-testid="stForm"] {{
    background: #FFFFFF;
    border: 1px solid #EAE4ED;
    border-radius: 16px;
    padding: 23px;
    box-shadow: 0 3px 12px rgba(65, 75, 100, 0.035);
}}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {{
    background-color: #FFFFFF;
    border-radius: 9px;
    border-color: #DEDDE8;
}}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {{
    background: linear-gradient(
        100deg,
        {COLORS["pink_dark"]},
        {COLORS["blue_dark"]},
        {COLORS["lavender_dark"]}
    );
    color: {COLORS["slate"]};
    border: none;
    border-radius: 10px;
    font-weight: 750;
    min-height: 43px;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover {{
    border: 1px solid {COLORS["lavender_dark"]};
    color: {COLORS["slate"]};
}}

/* PREDICTION RESULT */

.result-card {{
    background: linear-gradient(
        110deg,
        {COLORS["pink"]},
        {COLORS["blue"]},
        {COLORS["lavender"]}
    );
    border: 1px solid #E8DFEA;
    padding: 25px;
    border-radius: 16px;
    margin-top: 15px;
}}

.result-title {{
    color: #68758D;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.5px;
}}

.result-value {{
    color: {COLORS["slate"]};
    font-size: 30px;
    font-weight: 800;
    margin-top: 7px;
}}

/* DATAFRAME */

[data-testid="stDataFrame"] {{
    border: 1px solid #EAE4ED;
    border-radius: 12px;
}}

/* DIVIDERS */

hr {{
    border-color: #E8E3ED;
}}

/* FOOTER */

.footer {{
    text-align: center;
    color: #9299A9;
    font-size: 12px;
    padding-top: 25px;
}}

</style>
""", unsafe_allow_html=True)

# =========================================================
# REUSABLE FUNCTIONS
# =========================================================

def show_hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-title">{title}</div>
        <p class="hero-subtitle">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def show_metric(label, value, note):
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">{label}</div>
        <div class="card-value">{value}</div>
        <div class="card-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def show_footer():
    st.markdown("""
    <div class="footer">
        Breast Cancer Survival Status Classification
        <br>
        Machine Learning Portfolio Project
    </div>
    """, unsafe_allow_html=True)


def style_chart(ax, title):
    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        color=COLORS["slate"],
        pad=15
    )
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E8E3ED")
    ax.spines["bottom"].set_color("#E8E3ED")
    ax.tick_params(colors="#65748B", labelsize=9)
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("## 🎀 Breast Cancer Analysis")
st.sidebar.caption("Survival Status Classification")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Survival Prediction", "Model Insights"]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Project Overview")
st.sidebar.caption("Dataset-based classification")
st.sidebar.caption("14 Input Features")
st.sidebar.caption("4 Machine Learning Models")

st.sidebar.markdown("---")
st.sidebar.caption("Python · Scikit-learn · Streamlit")


# =========================================================
# PAGE 1: SURVIVAL PREDICTION
# =========================================================

if page == "Survival Prediction":

    show_hero(
        "Breast Cancer Survival Analysis",
        "An interactive machine learning application for exploring survival status classification."
    )

    st.markdown("### Patient and Tumour Information")

    st.caption(
        "Enter the 14 dataset features and select a trained "
        "classification model to generate a prediction."
    )

    with st.form("prediction_form"):

        input_values = {}

        # DEMOGRAPHIC INFORMATION

        st.markdown(
            '<div class="section-heading">01 · Demographic Information</div>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)

        with c1:

            input_values["Age"] = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=50
            )

            for col in ["Race", "Marital Status"]:

                options = feature_encoders[col].classes_.tolist()

                selected = st.selectbox(col, options)

                input_values[col] = feature_encoders[col].transform(
                    [str(selected)]
                )[0]

        with c2:

            input_values["Tumor Size"] = st.number_input(
                "Tumour Size",
                min_value=0,
                value=20
            )

            input_values["Regional Node Examined"] = st.number_input(
                "Regional Nodes Examined",
                min_value=0,
                value=10
            )

            input_values["Reginol Node Positive"] = st.number_input(
                "Regional Nodes Positive",
                min_value=0,
                value=2
            )

        st.markdown("---")

        # TUMOUR CLASSIFICATION

        st.markdown(
            '<div class="section-heading">02 · Tumour Classification</div>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)

        tumour_groups = [
            ["T Stage ", "N Stage", "6th Stage"],
            ["differentiate", "Grade", "A Stage"]
        ]

        for column, group in zip([c1, c2], tumour_groups):

            with column:

                for col in group:

                    options = feature_encoders[col].classes_.tolist()

                    selected = st.selectbox(
                        col.strip().title(),
                        options
                    )

                    input_values[col] = feature_encoders[col].transform(
                        [str(selected)]
                    )[0]

        st.markdown("---")

        # HORMONE STATUS

        st.markdown(
            '<div class="section-heading">03 · Hormone Receptor Status</div>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)

        for column, col in zip(
            [c1, c2],
            ["Estrogen Status", "Progesterone Status"]
        ):

            with column:

                options = feature_encoders[col].classes_.tolist()

                selected = st.selectbox(col, options)

                input_values[col] = feature_encoders[col].transform(
                    [str(selected)]
                )[0]

        st.markdown("---")

        # MODEL SELECTION

        st.markdown(
            '<div class="section-heading">04 · Classification Model</div>',
            unsafe_allow_html=True
        )

        model_name = st.selectbox(
            "Choose a trained model",
            list(models.keys()),
            index=list(models.keys()).index("Random Forest")
        )

        submitted = st.form_submit_button(
            "✨ Generate Prediction",
            use_container_width=True
        )

    # PREDICTION OUTPUT

    if submitted:

        if (
            input_values["Reginol Node Positive"]
            > input_values["Regional Node Examined"]
        ):

            st.error(
                "Regional nodes positive cannot exceed regional "
                "nodes examined. Please correct these values."
            )

        else:

            input_df = pd.DataFrame(
                [[input_values[col] for col in feature_columns]],
                columns=feature_columns
            )

            selected_model = models[model_name]

            if model_name == "KNN":
                model_input = scaler.transform(input_df)
            else:
                model_input = input_df

            prediction = selected_model.predict(model_input)

            predicted_status = target_encoder.inverse_transform(
                prediction
            )[0]

            st.markdown("---")
            st.markdown("### Prediction Result")

            st.markdown(f"""
            <div class="result-card">
                <div class="result-title">MODEL CLASSIFICATION OUTPUT</div>
                <div class="result-value">{predicted_status}</div>
                <div class="card-note">Selected model: {model_name}</div>
            </div>
            """, unsafe_allow_html=True)

            if hasattr(selected_model, "predict_proba"):

                probabilities = selected_model.predict_proba(
                    model_input
                )[0]

                probability_df = pd.DataFrame({
                    "Status": target_encoder.inverse_transform(
                        selected_model.classes_
                    ),
                    "Probability": probabilities
                })

                st.markdown("#### Model Class Probabilities")

                st.bar_chart(
                    probability_df.set_index("Status"),
                    color=COLORS["pink_dark"]
                )

    st.markdown("---")

    st.info(
        "Educational demonstration only. This application is not "
        "a medical diagnostic or clinical survival prediction tool."
    )

    show_footer()


# =========================================================
# PAGE 2: MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    show_hero(
        "Breast Cancer Model Insights",
        "Explore dataset characteristics, classification performance and model evaluation."
    )

    # -----------------------------------------------------
    # DATASET OVERVIEW
    # -----------------------------------------------------

    st.markdown("### Dataset at a Glance")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric(
            "Total Records",
            "4,024",
            "Dataset observations"
        )

    with c2:
        show_metric(
            "Input Features",
            "14",
            "Predictor variables"
        )

    with c3:
        show_metric(
            "Target Classes",
            "2",
            "Alive and Dead"
        )

    with c4:
        show_metric(
            "Models Evaluated",
            "4",
            "Classification algorithms"
        )

    st.markdown("---")

    # -----------------------------------------------------
    # TARGET DISTRIBUTION
    # -----------------------------------------------------

    st.markdown("### Target Variable Distribution")

    left, right = st.columns([1.3, 1])

    target_labels = ["Alive", "Dead"]
    target_values = [3408, 616]

    with left:

        fig, ax = plt.subplots(figsize=(7, 3.5))

        wedges, texts, autotexts = ax.pie(
            target_values,
            labels=target_labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=[
                COLORS["pink_dark"],
                COLORS["blue_dark"]
            ],
            wedgeprops={
                "width": 0.42,
                "edgecolor": "white",
                "linewidth": 3
            },
            textprops={"color": COLORS["slate"]}
        )

        for text in autotexts:
            text.set_fontweight("bold")
            text.set_color(COLORS["slate"])

        ax.set_title(
            "Distribution of Survival Status",
            color=COLORS["slate"],
            fontweight="bold"
        )

        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        st.markdown("#### Class Summary")

        show_metric(
            "Alive",
            "84.69%",
            "3,408 records"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        show_metric(
            "Dead",
            "15.31%",
            "616 records"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.warning(
            "The target variable is imbalanced, with Alive "
            "representing the majority class."
        )

    st.markdown("---")

    # -----------------------------------------------------
    # MODEL COMPARISON DATA
    # -----------------------------------------------------

    st.markdown("### Model Performance Comparison")

    st.caption(
        "Test-set evaluation results after hyperparameter tuning. "
        "Precision, recall and F1-score refer to the Dead class."
    )

    results = pd.DataFrame({
        "Model": [
            "KNN",
            "Naive Bayes",
            "Decision Tree",
            "Random Forest"
        ],
        "Accuracy (%)": [81.54, 78.73, 68.87, 74.09],
        "Precision": [0.33, 0.33, 0.27, 0.30],
        "Recall": [0.20, 0.39, 0.59, 0.51],
        "F1-Score": [0.25, 0.36, 0.37, 0.38]
    })

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Accuracy (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "Precision": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Recall": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "F1-Score": st.column_config.NumberColumn(
                format="%.2f"
            )
        }
    )

    st.markdown("---")

    # -----------------------------------------------------
    # COLOURFUL PERFORMANCE CHARTS
    # -----------------------------------------------------

    st.markdown("### Visual Performance Analysis")

    st.caption(
        "Compare the performance of all four classification algorithms."
    )

    # ACCURACY CHART

    fig, ax = plt.subplots(figsize=(10, 4))

    bars = ax.bar(
        results["Model"],
        results["Accuracy (%)"],
        color=CHART_COLORS[:4],
        width=0.58,
        edgecolor="white",
        linewidth=2
    )

    style_chart(ax, "Model Accuracy Comparison")

    ax.set_ylabel("Accuracy (%)", color=COLORS["muted"])
    ax.set_ylim(0, 100)

    for bar, value in zip(bars, results["Accuracy (%)"]):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{value:.2f}%",
            ha="center",
            fontweight="bold",
            color=COLORS["slate"],
            fontsize=9
        )

    fig.patch.set_facecolor("#FFFFFF")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # PRECISION AND RECALL CHART

    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.arange(len(results))
    width = 0.32

    precision_bars = ax.bar(
        x - width / 2,
        results["Precision"],
        width,
        label="Precision",
        color=COLORS["pink_dark"],
        edgecolor="white"
    )

    recall_bars = ax.bar(
        x + width / 2,
        results["Recall"],
        width,
        label="Recall",
        color=COLORS["blue_dark"],
        edgecolor="white"
    )

    style_chart(ax, "Precision vs Recall")

    ax.set_xticks(x)
    ax.set_xticklabels(results["Model"])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.75)

    ax.legend(
        frameon=False,
        labelcolor=COLORS["slate"]
    )

    for bars in [precision_bars, recall_bars]:

        for bar in bars:

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{bar.get_height():.2f}",
                ha="center",
                fontsize=8,
                color=COLORS["slate"]
            )

    fig.patch.set_facecolor("#FFFFFF")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # F1 SCORE CHART

    fig, ax = plt.subplots(figsize=(10, 3.8))

    bars = ax.barh(
        results["Model"],
        results["F1-Score"],
        color=CHART_COLORS[:4],
        edgecolor="white",
        height=0.55
    )

    style_chart(ax, "F1-Score Comparison")

    ax.set_xlabel("F1-Score")
    ax.set_xlim(0, 0.5)

    for bar, value in zip(bars, results["F1-Score"]):

        ax.text(
            value + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontweight="bold",
            color=COLORS["slate"]
        )

    fig.patch.set_facecolor("#FFFFFF")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # COMBINED METRIC CHART

    fig, ax = plt.subplots(figsize=(10, 4.2))

    x = np.arange(len(results))
    width = 0.23

    metrics = [
        ("Precision", COLORS["pink_dark"]),
        ("Recall", COLORS["blue_dark"]),
        ("F1-Score", COLORS["lavender_dark"])
    ]

    for i, (metric, color) in enumerate(metrics):

        ax.bar(
            x + (i - 1) * width,
            results[metric],
            width,
            label=metric,
            color=color,
            edgecolor="white"
        )

    style_chart(ax, "Combined Classification Metrics")

    ax.set_xticks(x)
    ax.set_xticklabels(results["Model"])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.75)

    ax.legend(
        frameon=False,
        labelcolor=COLORS["slate"]
    )

    fig.patch.set_facecolor("#FFFFFF")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("---")

    # -----------------------------------------------------
    # KEY FINDINGS
    # -----------------------------------------------------

    st.markdown("### Key Model Findings")

    a, b, c = st.columns(3)

    with a:

        st.markdown(f"""
        <div class="info-card" style="background:{COLORS["pink"]};">
            <div class="card-label">HIGHEST ACCURACY</div>
            <div class="card-value">81.54%</div>
            <div class="card-note">KNN</div>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown(f"""
        <div class="info-card" style="background:{COLORS["blue"]};">
            <div class="card-label">HIGHEST RECALL</div>
            <div class="card-value">0.59</div>
            <div class="card-note">Decision Tree</div>
        </div>
        """, unsafe_allow_html=True)

    with c:

        st.markdown(f"""
        <div class="info-card" style="background:{COLORS["lavender"]};">
            <div class="card-label">HIGHEST F1-SCORE</div>
            <div class="card-value">0.38</div>
            <div class="card-note">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Interpretation")

    st.markdown("""
    - **KNN:** Recorded the highest accuracy among the tuned models.
    - **Naive Bayes:** Achieved a Dead-class recall of 0.39.
    - **Decision Tree:** Achieved the highest Dead-class recall of 0.59.
    - **Random Forest:** Achieved the highest Dead-class F1-score of 0.38.
    """)

    st.info(
        "Accuracy alone is not sufficient for evaluating an imbalanced "
        "dataset. Precision, recall and F1-score provide additional "
        "insight into classification performance."
    )

    st.markdown("---")

    # -----------------------------------------------------
    # MODEL DEVELOPMENT WORKFLOW
    # -----------------------------------------------------

    st.markdown("### Model Development Workflow")

    workflow = [
        (
            "01",
            "Data Preprocessing",
            "Categorical feature encoding and data preparation",
            COLORS["pink"]
        ),
        (
            "02",
            "Feature Preparation",
            "Excluded Survival Months to prevent target leakage",
            COLORS["blue"]
        ),
        (
            "03",
            "Train-Test Split",
            "70% training and 30% testing with stratification",
            COLORS["lavender"]
        ),
        (
            "04",
            "Feature Scaling",
            "MinMax scaling applied for KNN",
            COLORS["sage"]
        ),
        (
            "05",
            "Hyperparameter Tuning",
            "GridSearchCV with 5-fold cross-validation",
            COLORS["peach"]
        ),
        (
            "06",
            "Model Evaluation",
            "Accuracy, precision, recall and F1-score",
            COLORS["blue"]
        )
    ]

    for number, title, description, background in workflow:

        st.markdown(f"""
        <div class="info-card"
             style="background:{background}; margin-bottom:11px; min-height:78px;">
            <span style="font-weight:800; color:{COLORS["slate"]};">
                {number}
            </span>
            &nbsp;&nbsp;
            <span style="font-weight:750; color:{COLORS["slate"]};">
                {title}
            </span>
            <br>
            <span style="font-size:13px; color:#65748B;">
                {description}
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption(
        "Educational machine learning project. Evaluation results "
        "reflect the dataset and experimental setup used in this project. "
        "Not intended for clinical decision-making."
    )

    show_footer()
