# Spam Email Detection Using NLP

This project trains a spam detection model with TF-IDF features and compares three machine learning classifiers:

- Naive Bayes
- Logistic Regression
- Support Vector Machine

The final trained model is saved as a lightweight Python module that can be imported into another email filtering system.

## Model Results

Using the Kaggle SMS Spam Collection dataset, the training pipeline produced these results:

| Model | Cross-validation accuracy |
| --- | --- |
| SVM | 0.984 (+/- 0.003) |
| Logistic Regression | 0.980 (+/- 0.002) |
| Naive Bayes | 0.956 (+/- 0.004) |

Best model: SVM

Holdout accuracy: 0.985

Classification report:

```text
              precision    recall  f1-score   support

         ham       0.99      0.99      0.99       966
        spam       0.94      0.95      0.94       149

    accuracy                           0.98      1115
   macro avg       0.97      0.97      0.97      1115
weighted avg       0.98      0.98      0.98      1115
```

Confusion matrix:

```text
[[957   9]
 [  8 141]]
```

## What You Need

- Python 3.10 or newer
- A CSV dataset with around 5,500 emails or messages
- Two dataset columns:
  - `label`: values like `spam` and `ham`
  - `message`: the email or SMS text

A small sample file is included in the `data` folder only for testing the code. For the real project, use a full dataset such as the SMS Spam Collection dataset.

Save your real dataset with this exact file name:

```text
spam.csv
```

Place that file inside the `data` folder.

## Step-by-Step Guide

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Add your dataset

Place your real dataset inside the `data` folder.

The file name should be:

```text
spam.csv
```

Do not include `/` or `\` in the file name. Those characters are only used in commands to show the folder path.

Your CSV should look like this:

```csv
label,message
ham,Are we meeting today?
spam,Congratulations, you won a free prize!
```

If your columns have different names, pass them while training:

```powershell
python train.py --data data/spam.csv --label-column category --text-column text
```

For the classic Kaggle SMS Spam Collection file, Excel may show each full row in one column, like `ham message text`. That file is usually tab-separated and has no header. Use:

```powershell
python train.py --data data/spam.csv --sep tab --no-header
```

### 4. Train and compare models

```powershell
python train.py
```

The script will:

- tokenize and vectorize text using TF-IDF
- train Naive Bayes, Logistic Regression, and SVM
- compare models using cross-validation
- print accuracy, classification report, and confusion matrix
- save the best model to `models/spam_detector.joblib`

### 5. Test a prediction

```powershell
python predict.py "Congratulations you won a free cash prize claim now"
```

### 6. Use it inside another Python project

```python
from src.spam_detector import SpamDetector

detector = SpamDetector("models/spam_detector.joblib")
result = detector.predict("Limited time offer claim your reward now")

print(result.label)
print(result.spam_probability)
```

## Project Structure

```text
.
├── data/
│   └── spam_sample.csv
├── models/
├── src/
│   ├── __init__.py
│   └── spam_detector.py
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

## Suggested Resume Description

Built a spam email detection system using NLP techniques including tokenization and TF-IDF feature extraction. Compared Naive Bayes, Logistic Regression, and SVM models using cross-validation, then deployed the best-performing classifier as a reusable Python module for email filtering integration.
