# Sentiment Analysis using NLP and Machine Learning

A Streamlit web application that classifies customer reviews into **Positive**, **Negative**, or **Neutral** sentiment.

## Features

- Single-review sentiment prediction
- Bulk analysis from CSV and Excel (`.xlsx`) files
- Text cleaning preview
- Prediction confidence when the model provides probabilities
- Sentiment distribution charts
- Download results as CSV or Excel

## Model and text processing

The application loads the saved scikit-learn pipeline from `final_sentiment_pipeline.pkl`. The pipeline uses TF-IDF text features and Logistic Regression.

The app's preprocessing function lowercases text, removes URLs, HTML tags and punctuation, normalizes whitespace, and removes English stop words while retaining common negation words.

## Project files

```text
sentiment-analysis/
├── app.py
├── final_sentiment_pipeline.pkl
├── requirements.txt
├── README.md
├── .gitignore
└── sample_reviews.csv
```

## Run locally

### 1. Install Python

Use Python 3.10 or newer. Python 3.11 or 3.12 is a sensible choice for a local environment.

### 2. Open a terminal in this project folder

Create and activate a virtual environment.

**Windows:**
```bash
py -3.11 -m venv .venv
.venv\\Scripts\\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The scikit-learn version is pinned to `1.9.0` to match the version recorded in the supplied model file. Loading pickle/joblib models with a different scikit-learn version can produce compatibility warnings or errors.

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser.

## Try the bulk upload

Use `sample_reviews.csv` in the **Bulk Analysis** tab. Select the `review` column and click **Analyze All Reviews**.

## Upload to GitHub

1. Sign in to GitHub and create a **new repository**.
2. Give it a name such as `sentiment-analysis-nlp`.
3. Choose Public or Private as you prefer. Do not initialize it with a README because this folder already contains one.
4. Upload the files in this folder, including `app.py`, `final_sentiment_pipeline.pkl`, `requirements.txt`, `README.md`, `.gitignore`, and `sample_reviews.csv`.
5. Commit the upload.

Alternatively, from a terminal opened in this folder:

```bash
git init
git add .
git commit -m "Add sentiment analysis Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/sentiment-analysis-nlp.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and adjust the repository name if you chose a different one. If Git asks you to authenticate, complete GitHub's browser sign-in flow or use an approved authentication method; do not put a password or token in the remote URL.

## Deploy with Streamlit Community Cloud (optional)

1. Push this repository to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Create an app and select this GitHub repository.
4. Set the main file path to `app.py`.
5. Deploy. Keep `requirements.txt` and `final_sentiment_pipeline.pkl` in the repository root.

## Important notes

- Only upload a model file that you created or are authorized to share.
- Joblib/pickle files can execute code when loaded. Only load this model from a trusted source.
- The model's predicted confidence is not a guarantee of real-world accuracy.
- Do not upload private customer data, API keys, passwords, or other secrets.
