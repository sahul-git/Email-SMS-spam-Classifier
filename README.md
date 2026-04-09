# Email/SMS Spam Classifier

A machine learning project that classifies text messages as **Spam** or **Not Spam (Ham)** using NLP preprocessing, TF-IDF vectorization, and a Naive Bayes model.

## Project Overview

This project includes:
- model training and analysis in `spamdetection.ipynb`
- an interactive Streamlit app in `app.py`
- deployment files (`Procfile`, `setup.sh`)

The app loads:
- `vectorizer.pkl` (trained TF-IDF vectorizer)
- `model.pkl` (trained classifier)

## Dataset Details

The dataset file is `spam.csv`.

From the notebook workflow:
- initial dataset shape: `5572 x 5`
- dropped extra empty columns: `Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`
- duplicate rows before cleaning: `403`
- duplicate rows after cleaning: `0`
- final usable rows: `5169`

Class distribution after cleaning (`target`):
- Ham (`0`): `4516`
- Spam (`1`): `653`

## Preprocessing Pipeline

Text preprocessing in both notebook/app:
1. convert text to lowercase
2. tokenize with NLTK
3. keep only alphanumeric tokens
4. remove stopwords and punctuation
5. apply Porter stemming
6. transform using `TfidfVectorizer(max_features=3000)`

## Models Evaluated

The notebook compares:
- `GaussianNB`
- `MultinomialNB`
- `BernoulliNB`

Key evaluation results (test split `20%`, `random_state=2`):

- **GaussianNB**
  - Accuracy: `0.8694`
  - Precision: `0.5068`

- **MultinomialNB** (selected and saved)
  - Accuracy: `0.9710`
  - Precision: `1.0000`
  - Confusion Matrix:
    - `[[896, 0], [30, 108]]`

- **BernoulliNB**
  - Accuracy: `0.9836`
  - Precision: `0.9919`

> Note: The notebook saves `MultinomialNB` and TF-IDF artifacts as `model.pkl` and `vectorizer.pkl`.

## Project Structure

```text
.
├── app.py
├── spamdetection.ipynb
├── spam.csv
├── requirements.txt
├── Procfile
├── setup.sh
└── README.md
```

## Installation and Local Run

### 1) Clone and enter project

```bash
git clone <your-repo-url>
cd "Email-SMS spam classifier"
```

### 2) Create virtual environment (recommended)

```bash
python -m venv venv
```

Activate:
- Windows (PowerShell): `.\venv\Scripts\Activate.ps1`
- macOS/Linux: `source venv/bin/activate`

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Download required NLTK resources

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 5) Ensure model artifacts exist

Before launching the app, make sure these files are present in the project root:
- `model.pkl`
- `vectorizer.pkl`

If they are missing, run the notebook (`spamdetection.ipynb`) cells that train and save the model.

### 6) Start Streamlit app

```bash
streamlit run app.py
```

## Deployment Notes

This repo already includes:
- `Procfile`: runs `setup.sh` and Streamlit
- `setup.sh`: creates Streamlit config for platform port binding

Useful for deployment targets like Heroku/Render-style setups.

## Current Known Issue

In `app.py`, the title text has a typo (`Span` instead of `Spam`).  
It does not affect model prediction behavior.

