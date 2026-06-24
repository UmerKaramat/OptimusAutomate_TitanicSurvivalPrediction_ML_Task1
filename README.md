# Titanic Survival Prediction

## Project Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning classification models. The dataset contains information such as passenger class, gender, age, fare, and family details.

The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, and comparison of multiple machine learning algorithms.

---

## Dataset

The Titanic dataset contains passenger information, including:

* PassengerId
* Survived
* Pclass
* Name
* Sex
* Age
* SibSp
* Parch
* Ticket
* Fare
* Cabin
* Embarked

Target Variable:

* **Survived**

  * 0 = Did Not Survive
  * 1 = Survived

---

## Project Workflow

### 1. Data Loading

* Loaded the Titanic dataset using Pandas.

### 2. Exploratory Data Analysis (EDA)

* Displayed dataset information.
* Checked dataset shape.
* Identified missing values.
* Analyzed survival distribution.

### 3. Data Cleaning

* Filled missing Age values using the mean.
* Filled missing Embarked values using the mode.
* Removed unnecessary columns.
* Removed duplicate records.

### 4. Feature Engineering

* Converted categorical features into numerical values using Label Encoding.
* Selected relevant features for model training.

### 5. Model Training

Two machine learning models were trained:

1. Logistic Regression
2. Random Forest Classifier

### 6. Model Evaluation

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

### 7. Visualization

Matplotlib was used to create:

* Survival Distribution Chart
* Model Accuracy Comparison Chart

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib

---

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run the Python file:

```bash
python titanic_survival_prediction.py
```

---

## Results

The project compares Logistic Regression and Random Forest models to determine which performs better on the Titanic dataset.

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1 Score

---

## Learning Outcomes

Through this project, the following machine learning concepts were practiced:

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Feature Scaling
* Logistic Regression
* Random Forest Classification
* Model Evaluation
* Data Visualization

---

## Author

Umer Karamat

Machine Learning Internship Project – Optimus Automate
