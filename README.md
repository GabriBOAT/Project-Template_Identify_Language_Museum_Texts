# Museum Texts – Language Identification

A machine-learning model that **identifies the language** (Italian, English or German) of short museum artwork descriptions.

The pipeline cleans the raw texts, transforms them into **character n-gram** Bag-of-Words features and compares three classifiers, selecting the best one on a held-out test set.

## Dataset

- **294** museum artwork descriptions, 2 columns: `Testo` (text) and `Codice Lingua` (language code).
- **3 classes:** Italian (`it`), English (`en`), German (`de`).
- Perfectly balanced: **98 examples per language**, no missing values, no duplicates.
- Mostly **very short texts** (~97.6% with fewer than 10 words).

## Approach

| Step | Description |
|------|-------------|
| **EDA** | Length, non-ASCII characters, numbers and punctuation analysis per language. |
| **Preprocessing** | Lowercasing, number removal, selective punctuation removal, whitespace normalization, multilingual stopword removal. |
| **Vectorization** | `CountVectorizer` with `analyzer='char_wb'` and `ngram_range=(2, 4)` (character n-grams, ideal for short-text language detection). |
| **Models** | Naive Bayes, LinearSVC, Logistic Regression — compared via 5-Fold cross-validation and a final test-set evaluation. |
| **Selection** | The model with the highest test accuracy is chosen dynamically (Logistic Regression in the documented run). |

### Why character n-grams + Bag-of-Words?
Texts are very short, so a word-level BoW would be too sparse. Character n-grams capture morphological/orthographic patterns tied to the language. With balanced, length-homogeneous data, plain counts (BoW) are sufficient and simpler than TF-IDF without information loss.

## Key fix: no data leakage
The dataset is **split before vectorizing**. The `CountVectorizer` is fit **only on the training set** (`fit_transform`) and the test set is **only transformed** (`transform`), so test information never leaks into the training vocabulary.

## Project structure

```
Project-Modello_Identifica_Lingua_Testi_Museo/
├── MuseumLangID.ipynb   # Full notebook: EDA, preprocessing, modeling, evaluation
└── README.md
```

## Usage

```bash
jupyter notebook MuseumLangID.ipynb
```

Then run all cells (the dataset is loaded directly from a public URL).

## Requirements

- Python 3.8+
- `numpy`, `pandas`, `nltk`, `matplotlib`, `seaborn`, `scikit-learn`

```bash
pip install numpy pandas nltk matplotlib seaborn scikit-learn
```

> On first run, NLTK downloads the `stopwords` and `punkt` resources automatically.

## Possible improvements
- Test models that **keep** the stopwords, since stopwords can be useful signals for language identification.

## License

Released for educational purposes.

