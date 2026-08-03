# Customer Churn Prediction API
ITS RUNING PUBLICKY ON ==> Available at your primary URL https://customer-churn-prediction-api-1-qr2p.onrender.com

## Overview

This project is a Machine Learning-powered REST API that predicts whether a customer is likely to churn based on customer demographics, account information, and subscribed services.

The model was trained using the Telco Customer Churn dataset and deployed using FastAPI.

## Features

* Predict customer churn in real time
* Multiple machine learning models evaluated during development
* Data preprocessing using Scikit-Learn Pipelines
* Automatic feature encoding and scaling
* REST API built with FastAPI
* Interactive API documentation with Swagger UI

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* FastAPI
* Uvicorn
* Joblib

## Project Structure

```text
CUSTOMER_CURN_PREDICTION/
│
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
│
├── Notebook/
│   └── project.ipynb
│
└── data/
    └── Telco-Customer-Churn.csv
```

## Dataset

The project uses the Telco Customer Churn dataset containing customer information such as:

* Gender
* Senior Citizen Status
* Partner
* Dependents
* Tenure
* Internet Service
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges

### Target Variable

```text
Churn
├── Yes
└── No
```

## Data Preprocessing

The following preprocessing steps were performed:

1. Removed the `customerID` column because it does not contribute to prediction.
2. Handled categorical and numerical features separately.
3. Applied One-Hot Encoding to categorical variables.
4. Applied Standard Scaling to numerical variables.
5. Split data into training and testing sets.

## Machine Learning Models Evaluated

The following classification algorithms were tested:

* Logistic Regression
* Random Forest Classifier
* Decision Tree Classifier
* K-Nearest Neighbors (KNN)

Model evaluation was performed using:

* Accuracy Score
* Confusion Matrix
* Classification Report
* Cross Validation

## Running the Project

### 1. Clone the Repository

```bash
git clone <repository-url>
cd CUSTOMER_CURN_PREDICTION
```

### 2. Create Virtual Environment

```bash
python -m venv churn
```

### 3. Activate Virtual Environment

Windows:

```bash
churn\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the API

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Documentation

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

ReDoc:

```text
http://127.0.0.1:8000/redoc
```

## Sample Request

```json
{
  "gender": "Female",
  "seniorcitizen": 0,
  "partner": "Yes",
  "dependents": "No",
  "tenure": 12,
  "phoneservice": "Yes",
  "multiplelines": "No",
  "internetservice": "DSL",
  "onlinesecurity": "Yes",
  "onlinebackup": "No",
  "deviceprotection": "Yes",
  "techsupport": "No",
  "streamingtv": "No",
  "streamingmovies": "No",
  "contract": "Month-to-month",
  "paperlessbilling": "Yes",
  "paymentmethod": "Electronic check",
  "monthlycharges": 65.5,
  "totalcharges": 786.0
}
```

## Sample Response

```json
{
  "prediction": "No"
}
```

## Future Improvements

* Hyperparameter tuning
* Model versioning
* Docker containerization
* CI/CD pipeline integration
* Cloud deployment (Azure, AWS, or GCP)
* Prediction probability scores

## Author Wickliff Odoyo

Customer Churn Prediction using Machine Learning and FastAPI.
