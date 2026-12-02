**🎀 Breast Cancer Survival Status Classification**

An interactive Machine Learning application that explores breast cancer survival status classification using multiple supervised learning algorithms. Developed as a hands-on learning exercise to gain practical experience in the end-to-end Machine Learning workflow.

**📌 Overview**

This application uses patient and tumour-related attributes to classify survival status into two categories: **Alive** and **Dead**.

The implementation covers data preprocessing, categorical encoding, feature scaling, model training, hyperparameter tuning, model evaluation, and interactive prediction using Streamlit.

**🎯 Key Features**

- Interactive prediction interface built with Streamlit.
- Input collection using 14 patient and tumour-related features.
- Classification using four Machine Learning algorithms.
- Model selection to compare classification outputs.
- Class probability visualization where supported.
- Model performance comparison through evaluation metrics and charts.
- Dataset distribution and model insights visualization.

**🤖 Machine Learning Models**

1. K-Nearest Neighbors (KNN)
2. Naive Bayes
3. Decision Tree
4. Random Forest

**📊 Model Performance**

The models were evaluated on the test dataset using Accuracy, Precision, Recall, and F1-score.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| KNN | 81.54% | 0.33 | 0.20 | 0.25 |
| Naive Bayes | 78.73% | 0.33 | 0.39 | 0.36 |
| Decision Tree | 68.87% | 0.27 | 0.59 | 0.37 |
| Random Forest | 74.09% | 0.30 | 0.51 | 0.38 |

*Note: Precision, Recall, and F1-score represent the Dead class.*

**⚙️ Machine Learning Workflow**

1. **Data Preprocessing** – Categorical feature encoding and data preparation.
2. **Feature Preparation** – Exclusion of `Survival Months` to prevent target leakage.
3. **Train-Test Split** – 70% training and 30% testing using stratified sampling.
4. **Feature Scaling** – MinMaxScaler applied to KNN.
5. **Hyperparameter Tuning** – GridSearchCV with 5-fold cross-validation.
6. **Model Evaluation** – Performance comparison using classification metrics.

**🛠️ Technologies Used**

Python | Pandas | NumPy | Scikit-learn | Matplotlib | Streamlit | Joblib | Git | GitHub

**📂 Project Structure**

```text
Breast-Cancer-Survival-Analysis/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Model artifact required locally:**

`breast_cancer_artifacts.pkl`

The serialized model artifact is excluded from the Git repository. Place it in the project root directory before running the application.

**🚀 Installation and Setup**

**1. Clone the Repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the Project Directory**

```bash
cd Breast-Cancer-Survival-Analysis
```

**3. Install Dependencies**

```bash
py -3.11 -m pip install -r requirements.txt
```

**4. Add the Model Artifact**

Place `breast_cancer_artifacts.pkl` in the same directory as `app.py`.

**5. Run the Streamlit Application**

```bash
py -3.11 -m streamlit run app.py
```

The application will open in your default browser.

**📚 Learning Outcomes**

- Implementing supervised classification algorithms.
- Understanding categorical encoding and feature scaling.
- Performing hyperparameter optimization.
- Evaluating models using multiple classification metrics.
- Interpreting performance on an imbalanced dataset.
- Integrating trained ML models into an interactive web application.
- Managing application code using Git and GitHub.

**⚠️ Disclaimer**

This application is developed strictly for educational and demonstration purposes. It is not a medical diagnostic system and must not be used for clinical decisions or actual patient survival predictions.

---

**Learning, experimenting, and building practical Machine Learning skills.** 🚀
