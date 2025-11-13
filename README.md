# Twitter Sentiment Analysis — Logistic Regression & XGBoost

This repository contains a Jupyter notebook (`twitter-sentiment-analysis-logistic-regression.ipynb`) that demonstrates a complete NLP pipeline to classify tweet sentiment (Positive, Negative, Neutral, Irrelevant) using Bag-of-Words (BoW) with Logistic Regression and XGBoost. The notebook includes data preprocessing, exploratory visualizations, model training, and validation results.

**Diagram (High-level):** overview of the pipeline and modeling choices are provided below as mermaid diagrams.

```mermaid
flowchart TD
  A[Raw Data CSVs] --> B[Initial Load]
  B --> C[Basic Cleaning]
  C --> D[Lowercase & Regex Cleaning]
  D --> E[Tokenization]
  E --> F[Stopwords Removal?]
  E --> G[CountVectorizer (BoW)]
  G --> H[Train-Test Split]
  H --> I1[Logistic Regression]
  H --> I2[XGBoost Classifier]
  I1 --> J[Predictions & Metrics]
  I2 --> J
  J --> K[Validation on Holdout CSV]
  K --> L[Results & Analysis]
```

**Diagram (Model Training & Comparison):**

```mermaid
flowchart LR
  subgraph DATA[Prepared Features]
    X_train
    X_test
    X_val
  end
  X_train --> LR[Logistic Regression]
  X_train --> XGB[XGBoost Classifier]
  LR --> LR_eval[Accuracy | Confusion Matrix]
  XGB --> XGB_eval[Accuracy | Confusion Matrix]
  LR_eval --- Comparison[Compare Test vs Validation]
  XGB_eval --- Comparison
```

**Contents**
- **Project**: `twitter-sentiment-analysis-logistic-regression.ipynb` (notebook)
- **Purpose**: Demonstrate an end-to-end NLP classification workflow using BoW + Logistic Regression and BoW + XGBoost; show preprocessing, EDA (wordclouds, counts), modeling, and evaluation.

**Key Highlights**
- Preprocessing: lowercase, convert to string, remove special characters with regex.
- Tokenization: `nltk.word_tokenize` used in CountVectorizer tokenizer.
- Vectorization: `CountVectorizer` with configurable `ngram_range`. Example experiments: `(1,1)` (unigrams) and `(1,4)` (up to 4-grams).
- Models: `sklearn.linear_model.LogisticRegression` and `xgboost.XGBClassifier` (multi-class objective).
- Label encoding: `sklearn.preprocessing.LabelEncoder` used to map string labels to numeric form for XGBoost.

**Notebook Structure (mapping to notebook sections)**
- Initial data transformation: Loading CSVs, renaming columns, cleaning text.
- Plotting features: Wordclouds by label, counts per brand (barplot).
- Text analysis: tokenization, unique token counts, stopword listing.
- Logistic Regression modeling: BoW vectorization, train/test split, training and evaluation on holdout validation set.
- XGBoost modeling: label-encoding and training; comparison against Logistic Regression.
- Final remarks: accuracy observations and next steps.

**Detailed Steps & Notes**

**1) Data Loading and Structure**
- Expected CSVs: training and validation CSVs (original notebook used Kaggle paths). Columns after reading (no header) are renamed to: `id`, `information`, `type`, `text`.
- `information` is the entity/brand; `type` is the sentiment label.

**2) Preprocessing**
- Lowercasing: `.str.lower()` and conversion to string for robustness (`str()` for numeric tweets).
- Regex cleanup: `re.sub('[^A-Za-z0-9 ]+', ' ', x)` to remove special characters and reduce noise.
- Tokenization: `nltk.word_tokenize` used both for inspection and as a tokenizer passed to `CountVectorizer`.
- Stopwords: NLTK English stopwords used in the first BoW experiment; second BoW experiment omitted stopwords to include all tokens.

**3) Feature Engineering (Bag of Words experiments)**
- Experiment 1: `CountVectorizer(tokenizer=word_tokenize, stop_words=stop_words, ngram_range=(1,1))`
  - Basic unigram BoW excluding stopwords.
  - Used with `LogisticRegression(C=1, solver='liblinear', max_iter=200)`.
  - Test accuracy reported ≈ 81% and validation ≈ 91% in the notebook's experiment.
- Experiment 2: `CountVectorizer(tokenizer=word_tokenize, ngram_range=(1,4))`
  - Multi-gram BoW (1 to 4 grams), no stopwords filtering.
  - `LogisticRegression(C=0.9, solver='liblinear', max_iter=1500)` produced improved accuracy (~90% test, ~98% validation in the author's run).

**4) Modeling Details**
- Logistic Regression
  - Uses scikit-learn `LogisticRegression` with `liblinear` solver in this notebook.
  - Regularization parameter `C` tuned slightly between experiments.
  - Trained on `X_train_bow` and `y_train_bow`; predictions evaluated on `X_test_bow` and `X_val_bow`.

- XGBoost
  - Labels are encoded via `LabelEncoder()` to produce numeric labels for multi-class `XGBClassifier`.
  - Default parameters were tried first; the notebook author observed poorer results with defaults and suggested hyperparameter tuning is required.
  - Example params used in notebook: `objective='multi:softmax', n_estimators=1000, colsample_bytree=0.6, subsample=0.6`.

**5) Evaluation & Findings**
- The notebook shows that carefully choosing `ngram_range` and stopword handling can significantly affect performance.
- On the author's run: Logistic Regression with `(1,4)` n-grams performed best among experiments and outperformed the default XGBoost config.
- XGBoost required parameter tuning to compete with the tuned Logistic Regression in this notebook.

**6) Reproduce locally**

- Recommended environment (Python 3.8+):

PowerShell commands for setup (Windows PowerShell v5.1):

```powershell
# Create & activate venv (PowerShell)
python -m venv .venv;
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip;
pip install numpy pandas matplotlib seaborn scikit-learn nltk wordcloud xgboost

# Optional: write requirements
pip freeze > requirements.txt
```

- Run the notebook:

```powershell
# Launch Jupyter Notebook
jupyter notebook "twitter-sentiment-analysis-logistic-regression.ipynb"
```

**7) Suggested `requirements.txt` (minimal)**
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- nltk
- wordcloud
- xgboost

(Use `pip freeze` to capture exact versions after creating your virtual environment.)

**8) How the notebook maps to code blocks**
- The notebook follows a linear, reproducible flow: import & download stopwords, load CSVs, rename columns, clean text, EDA, tokenization, BoW vectorization, train/test split, train Logistic Regression, evaluate, try larger n-gram BoW, train Logistic Regression again, encode labels for XGBoost, train XGBoost, evaluate.

**9) Files & Structure**
- `twitter-sentiment-analysis-logistic-regression.ipynb` — primary notebook with all analysis and experiments.
- `README.md` — this document.

**10) Next steps & Improvements**
- Label auditing and cleaning: manually inspect ambiguous labels (e.g., "kill" labeled Positive) to correct label noise.
- Hyperparameter tuning: use `GridSearchCV` or `RandomizedSearchCV` for both `LogisticRegression` and `XGBClassifier`.
- Use TF-IDF or embedding-based features (Word2Vec / FastText / transformer embeddings) and fine-tune comparative models.
- Class imbalance handling: try class weighting or resampling if some classes are underrepresented.
- Model interpretability: present top coefficients for Logistic Regression and SHAP values for XGBoost.
- Pipeline automation: extract preprocessing into scikit-learn `Pipeline` objects and add unit tests.

**11) Troubleshooting**
- If `nltk` stopwords are missing, run in a Python cell before tokenization:

```python
import nltk
nltk.download('stopwords')
```

- Tokenizer compatibility: `CountVectorizer(tokenizer=word_tokenize)` expects a tokenizer that returns lists of tokens. If you encounter TypeErrors, remove the custom tokenizer and pass `analyzer='word'` or ensure `word_tokenize` is available.

**12) License & Contributing**
- This repository contains an educational notebook. If you reuse data or models, please cite sources and respect dataset licenses.
- Contributions: open an issue or pull request for improvements (cleaning, additional models, tests, or refactor into modular scripts).

---
