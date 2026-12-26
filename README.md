# Fake News Detection Using NLP and Machine Learning

A comparative text classification project using Natural Language Processing and supervised machine learning.

## Dataset

Source: https://huggingface.co/datasets/GonzaloA/fake_news

| Split | Articles |
|---|---:|
| Training | 24,353 |
| Validation | 8,117 |
| Test | 8,117 |
| Total | 40,587 |

Labels: 0 = Fake, 1 = Real.

## Methodology

- Text cleaning and normalization
- Exploratory data analysis and word clouds
- TF-IDF vectorization using 5,000 features
- Unigram and bigram representation
- Model training, validation and held-out testing

## Models

- Logistic Regression
- Random Forest with 100 decision trees
- TensorFlow Neural Network

## Original Validation Results

| Model | Accuracy | F1-score |
|---|---:|---:|
| Logistic Regression | 96.86% | 97.08% |
| Random Forest | 97.91% | 98.04% |
| Neural Network | 96.69% | 96.96% |

## Random Forest — Held-out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 97.77% |
| Precision | 99.01% |
| Recall | 96.79% |
| F1-score | 97.89% |

The final test evaluation used 8,117 articles.
Precision, recall and F1-score refer to label 1.

## Technologies

Python, Pandas, Scikit-learn, TensorFlow, Keras,
Matplotlib, Seaborn, Hugging Face Datasets and Google Colab.

## Running the Project

Open Fake_News_Detection.ipynb in Google Colab
and execute the cells sequentially.

For local execution, install the dependencies from
requirements.txt and open the notebook using Jupyter.

The dataset is downloaded directly from Hugging Face.

## Limitations

The results demonstrate classification performance on
the selected dataset rather than independent fact-checking
capability. Generalization to unfamiliar news sources
requires further evaluation.

## Authors

Sunderiya Uuganbayar and project collaborator.

Originally developed as a collaborative university project.
The held-out test evaluation and documentation were
added subsequently.
