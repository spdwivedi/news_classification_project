# News Article Classification Project

## Project Overview
This machine learning pipeline classifies news articles into categories (Business, Entertainment, Politics, Sport, Tech) using the BBC News Dataset. It utilizes TF-IDF for feature extraction and Logistic Regression for classification, implemented entirely via Python scripts.

## Dataset Source
**Source:** BBC News Dataset (Publicly available on Kaggle)
**Description:** Consists of 2,225 documents from the BBC news website corresponding to stories in five topical areas.

## Folder Structure
* **data/**: Contains `raw/news_data.csv` and `processed/processed_data.pkl`.
* **src/**: Modular Python scripts for preprocessing, features, training, and config.
* **models/**: Stores the trained `news_classifier.pkl` and `tfidf_vectorizer.pkl`.
* **results/**: Stores the evaluation metrics in `metrics.txt`.
* **main.py**: The entry point to run the entire pipeline.

## Steps to Run
1.  Install dependencies: `pip install -r requirements.txt`
2.  Place `news_data.csv` in `data/raw/`.
3.  Run the pipeline: `python main.py`

## Model Used
* **Algorithm:** Logistic Regression
* **Feature Extraction:** TF-IDF (Top 5000 features)

## Final Result Summary
* **Accuracy:** ~89%
* **Detailed Metrics:** See `results/metrics.txt`