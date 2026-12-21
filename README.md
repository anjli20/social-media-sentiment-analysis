# Social Media Sentiment Analysis

An end-to-end machine learning pipeline that cleans, explores and classifies the sentiment of social media posts. It compares four classifiers (Logistic Regression, Naive Bayes, Linear SVM and Random Forest) against a majority-class baseline.

## Overview

The dataset contains 732 posts from Twitter, Instagram and Facebook, each labelled with one of **190+ fine-grained emotions** (Joy, Excitement, Contentment, Gratitude and many more). Most of these labels appear only once or twice, which makes this a hard multi-class problem. The project covers:

- **Data cleaning**: whitespace normalisation, duplicate removal, dropping leftover index columns
- **Text preprocessing**: URL and mention removal, hashtag words kept, negative contractions expanded, stopwords removed **except negations** (`not`, `no`, `never`)
- **Exploratory analysis**: sentiment distribution by platform, country, hour of day and engagement (likes / retweets), plus word clouds per sentiment
- **Modelling**: TF-IDF (1–3-grams) and classifier pipelines, evaluated with accuracy and macro F1 on a stratified hold-out set
- **Deployment-ready output**: the best pipeline is saved with `joblib` and reloaded for live predictions

## Methodology Notes

- **No data leakage:** the data is split *before* TF-IDF is fitted, and the vectorizer is fitted only on the training set inside a scikit-learn `Pipeline`.
- **Rare labels:** labels with a single example are grouped into `Other (rare)` so that a stratified split is possible. The original labels are kept in the exported CSV.
- **Baseline comparison:** a `DummyClassifier` shows how much each model learns beyond always predicting the most common label.

## Limitations & Future Work

- With 190+ labels and about 700 posts, most classes have too few examples to learn reliably.
- Mapping the fine-grained emotions to broader groups (positive / negative / neutral) would give a more robust classifier.
- Stratified cross-validation and hyperparameter tuning (e.g. `C` for the linear models) would give more stable estimates.
- Transformer models (e.g. fine-tuned BERT) could capture context that TF-IDF misses.
