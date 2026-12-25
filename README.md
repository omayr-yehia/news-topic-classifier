# News Topic Classifier

Classifying news articles into World, Sports, Business or Sci/Tech using TF-IDF and Logistic Regression.

## Overview

This natural language processing project predicts the topic of a news article from its title and description. It includes a training notebook and a command-line script for classifying new text.

## Dataset

AG News, about 127,600 articles in four classes: `1` World, `2` Sports, `3` Business and `4` Sci/Tech. The notebook expects it as `data.csv` with the columns `Class Index`, `Title` and `Description`. The file is not included because of its size.

## Workflow

1. **Preparation:** combined the title and description into one text field.
2. **Data splitting:** 70% training and 30% testing (`random_state=42`).
3. **Vectorization:** TF-IDF, fitted on the training data only.
4. **Modeling:** Logistic Regression.
5. **Evaluation:** accuracy and confusion matrix.
6. **Export:** saved the model and vectorizer with `joblib`.

## Results

**Test accuracy: 91.35%**

| Topic | Recall |
|---|---|
| Sports | 98.1% |
| World | 89.8% |
| Sci/Tech | 89.8% |
| Business | 87.8% |

Most errors are between Business and Sci/Tech.

## Getting Started

```bash
git clone https://github.com/omayr-yehia/news-topic-classifier.git
cd news-topic-classifier
pip install -r requirements.txt
```

Add `data.csv` to the folder and run all cells in `Model.ipynb` to create the model files. Then run:

```bash
python inference.py
```

Type a headline to get its topic, or `b` to quit.

## Project Structure

```
├── Model.ipynb
├── inference.py
├── requirements.txt
└── README.md
```

## Future Improvements

- Compare with other models, such as Linear SVM or Naive Bayes.
- Tune the TF-IDF and model settings.

## Tech Stack

Python, pandas, scikit-learn, joblib, Jupyter Notebook

## Author

**Omayr Yehia Ahmad** · [GitHub](https://github.com/omayr-yehia)
