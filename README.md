# Home-Credit-Loan-Default-Prediction

Home Credit Loan Default Prediction
1. Project Overview
This project focuses on predicting whether a loan applicant is likely to experience payment difficulties or repay their loan on time using machine learning techniques.
Financial institutions face challenges when evaluating loan applications. Approving high-risk applicants can result in financial losses, while rejecting reliable applicants can limit access to financial services.
The objective of this project is to develop an end-to-end machine learning classification pipeline that predicts the likelihood of payment difficulties using applicant information.
2. Problem Statement
The project addresses a binary classification problem.
The target variable is:
TARGET = 1: Applicant experiences payment difficulties.
TARGET = 0: Applicant repays the loan on time.
The dataset contains significantly more repayment cases than payment-difficulty cases. Therefore, handling class imbalance and selecting appropriate evaluation metrics are important parts of this project.
3. Project Objectives
Inspect and understand the original dataset.
Identify and handle missing values and invalid entries.
Perform Exploratory Data Analysis (EDA).
Conduct statistical analysis and identify important relationships.
Create meaningful features through feature engineering.
Build a preprocessing and machine learning pipeline.
Train and compare different classification models.
Evaluate model performance and analyze prediction errors.
Prevent data leakage during model training and evaluation.
4. Dataset
The project uses the Home Credit Default Risk dataset from Kaggle.
Dataset source:
https://www.kaggle.com/competitions/home-credit-default-risk/data
The main training dataset contains 307,511 rows and 122 columns, including the target variable.
The dataset includes applicant information such as:
Income and credit amount
Employment information
Family and demographic information
Housing information
External credit-related scores
Dataset Download Instructions
Visit the Kaggle competition page.
Sign in to your Kaggle account.
Accept the competition rules if required.
Open the Data section.
Download the required dataset files.
Extract the downloaded files.
Place the files in the appropriate data folder as required by the notebooks.
5. Machine Learning Models
The following classification models are compared:
Logistic Regression without regularization
Logistic Regression with L1 regularization
Logistic Regression with L2 regularization
Decision Tree
Random Forest
Five-fold Stratified Cross-Validation is used to compare model performance while maintaining the class distribution across folds.
6. Evaluation Metrics
The models are evaluated using:
ROC-AUC: Measures the ability of a model to distinguish between the two classes.
Precision: Measures how many predicted payment-difficulty cases were actually payment-difficulty cases.
Recall: Measures how many actual payment-difficulty cases were correctly identified.
F1-score: Harmonic mean of precision and recall.
Log-Loss: Evaluates the quality of predicted probabilities.
Brier Score: Measures the mean squared difference between predicted probabilities and actual binary outcomes.
ROC curves and Precision-Recall curves are also used for model comparison.
7. Final Model Leaderboard
The following table summarizes the final model performance.

Model
CV ROC-AUC
Test ROC-AUC
Precision
Recall
F1-score
Logistic Regression - No Regularization
—
—
—
—
—
Logistic Regression - L1
—
—
—
—
—
Logistic Regression - L2
—
—
—
—
—
Decision Tree
—
—
—
—
—
Random Forest
—
—
—
—
—

The final model is selected using validation performance. The test dataset is reserved for final evaluation.
8. Technologies and Libraries
The project uses Python and the following libraries:
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
Jupyter Notebook / Google Colab
9. Details:
This project demonstrates an end-to-end machine learning workflow for loan default prediction.
It covers data cleaning, exploratory data analysis, statistical testing, feature engineering, preprocessing, model development and evaluation.
The project emphasizes the importance of handling imbalanced data, preventing data leakage and selecting appropriate evaluation metrics.
The final results provide a comparison of different classification models for identifying applicants who may experience payment difficulties.
10. Future Improvements
Further improvement of model performance.
Additional feature analysis.
Testing with additional applicant information.
Development of an interactive prediction interface.
11. References
Home Credit Default Risk Competition - Kaggle: https://www.kaggle.com/competitions/home-credit-default-risk
Scikit-learn Documentation: https://scikit-learn.org/stable/
Pandas Documentation: https://pandas.pydata.org/docs/

