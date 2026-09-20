# Credit Scoring Model

## Overview

This project predicts an individual's creditworthiness using machine learning classification techniques.

The project uses the UCI Statlog German Credit dataset and compares three classification models:

- Logistic Regression
- Decision Tree
- Random Forest

## Dataset

- Dataset: UCI Statlog German Credit Data
- Total records: 1,000
- Input features: 20
- Target classes:
  - Class 1 = Good Credit
  - Class 2 = Bad Credit
- Training samples: 800
- Testing samples: 200

The dataset contains financial and demographic attributes such as credit history, credit amount, savings, employment, age, housing and existing credits.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Google Colab

## Machine Learning Workflow

1. Load the dataset
2. Explore the data
3. Check missing values and duplicate records
4. Identify numerical and categorical features
5. Apply One-Hot Encoding to categorical features
6. Split the data into training and testing sets
7. Train Logistic Regression, Decision Tree and Random Forest models
8. Evaluate the models using Accuracy, Precision, Recall, F1-Score and ROC-AUC
9. Perform cost-sensitive evaluation using the dataset's cost matrix
10. Select Logistic Regression as the final model
11. Save the trained model using Joblib

## Model Results

### Logistic Regression

- Accuracy: 78.50%
- Precision: 82.12%
- Recall: 88.57%
- F1-Score: 85.22%
- ROC-AUC: 80.79%
- Cost: 151

### Decision Tree

- Accuracy: 64.50%
- Precision: 75.94%
- Recall: 72.14%
- F1-Score: 73.99%
- ROC-AUC: 67.60%
- Cost: 199

### Random Forest

- Accuracy: 78.50%
- Precision: 79.39%
- Recall: 93.57%
- F1-Score: 85.90%
- ROC-AUC: 80.27%
- Cost: 179

## Final Model

Logistic Regression was selected as the final model for this project.

It achieved:

- Accuracy: 78.50%
- Precision: 82.12%
- Recall: 88.57%
- F1-Score: 85.22%
- ROC-AUC: 80.79%
- Cost: 151

The UCI dataset provides a cost matrix in which predicting a bad-credit customer as good has a higher cost than predicting a good-credit customer as bad. Cost-sensitive evaluation was therefore included when comparing the models.

## Sample Prediction

The final model was tested on a new customer record.

Example prediction:

- Predicted Credit Class: Good Credit (Class 1)
- Prediction Confidence: 78.47%

The prediction was generated using the trained Logistic Regression pipeline.

## Project Structure

Credit-Scoring-Model/
- CodeAlpha_Credit_Scoring_Model.ipynb
- dataset.csv
- credit_scoring_model.pkl
- train_model.py
- requirements.txt
- README.md

## How to Run

### 1. Install dependencies

Run:
pip install -r requirements.txt

### 2. Train the model

Run:
python train_model.py

### 3. Use the saved model

The trained model is saved as:
credit_scoring_model.pkl

## Internship

This project was developed as part of the CodeAlpha Machine Learning Internship.

## Author

**Pranav Misal**

B.E. Artificial Intelligence & Machine Learning
