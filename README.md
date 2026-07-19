# CODTECH INTERNSHIP 2026
# Loan Approval Predictor

**Internship Project**  
**Intern ID:** CITS2751

## 📌 Overview
A binary classification project that predicts whether a loan application will be **approved or rejected**, based on applicant details such as income, credit history, education, and property area — using the Loan Prediction Dataset.

## 📊 Dataset
- Source: [Loan Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/ninzaami/loan-predication)
- 615 loan applications, 12 features (Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area)
- Target: `Loan_Status` — Approved (`Y`) or Rejected (`N`)

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Label Encoding, Standard Scaling, Logistic Regression)
- Matplotlib, Seaborn (visualizations)

## 🔍 Approach
1. Loaded and inspected the dataset for missing values
2. Handled missing values — mode imputation for categorical columns, median imputation for numerical columns
3. Explored key relationships visually (loan status distribution, credit history impact, income patterns)
4. Encoded categorical features using Label Encoding
5. Scaled numerical features using StandardScaler (needed since income/loan amount are on very different scales than binary flags)
6. Trained a **Logistic Regression** model
7. Evaluated using Accuracy, Precision, Recall, and F1 Score
8. Analyzed feature importance via model coefficients to identify what drives loan approval decisions

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | _add value_ |
| Precision | _add value_ |
| Recall | _add value_ |
| F1 Score | _add value_ |

(See notebook for full classification report and confusion matrix.)

## 🔑 Key Insight
**Credit History** emerged as the single strongest predictor of loan approval — applicants with a good credit history were approved at a much higher rate than those without one, regardless of income level.

## ⚠️ Notes on Dataset Size
This dataset is relatively small (615 rows), so accuracy is naturally lower than a dataset like mushroom classification with a cleaner separation. This is expected and not a modeling flaw — it reflects the real-world noisiness of loan approval decisions, which often factor in information not captured in this dataset (e.g. internal risk policies).

## 🚀 How to Run
1. Open `Loan_Approval_Predictor.ipynb` in Google Colab
2. Upload your `kaggle.json` API key when prompted
3. Run all cells sequentially

## 📷 Visualizations Included
- Loan approval status distribution
- Credit history vs loan approval
- Applicant income distribution by loan status
- Confusion matrix
- Feature importance (Logistic Regression coefficients)

## 🙌 Acknowledgements
Dataset originally compiled by Analytics Vidhya, sourced via Kaggle.
