# 🎯 NLP: Text Pre-processing Pipeline  
**Version:** 15‑July‑2026  
**Author:** M. Ghazel  

---

# 🏷️ Badges  
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-yellow?logo=pandas)
![spaCy](https://img.shields.io/badge/spaCy-NLP-green?logo=spacy)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Status](https://img.shields.io/badge/Status-Active-success)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

# 📌 Project Overview

This repository contains a complete **Natural Language Processing (NLP) preprocessing pipeline** implemented in Python using **Pandas**, **spaCy**, and **scikit‑learn**.

The workflow transforms raw children‑book descriptions into:

- normalized text  
- tokenized sequences  
- lemmatized tokens  
- stop‑word‑filtered text  
- vectorized numerical features (CountVectorizer + TF‑IDF)

---

# 📚 1. Text Preprocessing Pipeline

* A typical text preprocessing pipeline steps required before applying machine learning algorithms, include:
    - Data cleaning
    - Normalization
    - Vectorization.
    
* In this project, we shall explore:

    - Learning the standard natural language processing workflow, also called the NLP pipeline
    - Applying text cleaning and normalization techniques using Python’s Pandas and spaCy libraries
    - Understanding how to format text data in a way that a computer can process using vectorization with word counts and TF-IDF scores


| Category                     | Concepts                 | Description                                                   |
|------------------------------|---------------------------|---------------------------------------------------------------|
| Cleaning & Normalization*    | Lowercasing               | Convert all text to lowercase                                 |
|                              | Special Characters        | Remove punctuation & special characters using regular expressions |
|                              | Tokenization              | Split text into smaller units, like words or sentences        |
|                              | Stemming / Lemmatization  | Reduce words to their root or base form                       |
|                              | Stop Words                | Remove common, non-essential words                            |
|                              | Parts of Speech (POS) Tagging | Identify grammatical roles of words (nouns, verbs, etc.) |
| Vectorization                | Document-Term Matrix (DTM) | Represent text by word frequency, also known as Bag of Words |
|                              | TF-IDF                    | Extension of DTM that weights words based on their importance |


# 📚 2. Dataset

The notebook loads:

```
data/childrens_books.csv
```

Each record contains:

- Ranking  
- Title  
- Author  
- Year  
- Rating  
- Description  

Example:

> “Where the Wild Things Are follows Max, a young boy who imagines sailing…”

---

# 🧹 3. Text Preprocessing with Pandas

## ✔ Step 1 — Handle Missing Values  
Convert `NaN` → empty strings.

## ✔ Step 2 — Lowercase Normalization
```python
df['Description_Clean'] = df['Description'].str.lower()
```

## ✔ Step 3 — Remove \xa0 Characters
```python
df['Description_Clean'] = df['Description_Clean'].str.replace('\xa0', '')
```

## ✔ Step 4 — Remove Punctuation
```python
df['Description_Clean'] = df['Description_Clean'].str.replace(r'[^\w\s]', '', regex=True)
```

## ✔ Step 5 — Combine into a Function
```python
def pandas_text_pre_processing(text):
    if not isinstance(text, str):
        return ""
    output = text.lower()
    output = output.replace('\xa0', '')
    output = re.sub(r'[^\w\s]', '', output)
    return output
```

Apply:
```python
df['Description_Clean'] = df['Description_Clean'].apply(pandas_text_pre_processing)
```

---

# 🧠 4. Text Preprocessing with spaCy

## ✔ Load spaCy Model
```python
nlp = spacy.load('en_core_web_sm')
```

## ✔ Combined Function
```python
def token_lemma_nonstop(text):
    doc = nlp(text)
    output = [token.lemma_ for token in doc if not token.is_stop]
    return ''.join(output)
```

Apply:
```python
df['Description_Clean'] = df.Description_Clean.apply(token_lemma_nonstop)
```

---

# 🔢 5. Vectorization (Feature Extraction)

## 4.1 CountVectorizer
```python
cv = CountVectorizer()
dtm = cv.fit_transform(df.Description_Clean)
dtm_df = pd.DataFrame(dtm.toarray(), columns=cv.get_feature_names_out())
```

## Modified CountVectorizer
```python
cv2 = CountVectorizer(stop_words='english', min_df=0.1)
dtm2 = cv2.fit_transform(df.Description_Clean)
dtm_df2 = pd.DataFrame(dtm2.toarray(), columns=cv2.get_feature_names_out())
```

### Top 10 Most Common Terms
- story  
- book  
- child  
- young  
- illustration  
- reader  
- adventure  
- classic  
- theme  
- explore  

### Least Common Terms (≥10% documents)
- joy  
- perfect  
- favorite  
- embark  
- early  
- magical  
- importance  
- imagination  
- girl  
- imaginative  

---

# 📈 6. TF‑IDF Vectorizer

## Default TF‑IDF
```python
tv = TfidfVectorizer()
tfidf = tv.fit_transform(df.Description_Clean)
tfidf_df = pd.DataFrame(tfidf.toarray(), columns=tv.get_feature_names_out())
```

## Modified TF‑IDF
```python
tv2 = TfidfVectorizer(stop_words='english', min_df=0.1, max_df=0.5)
```

### Top Weighted Terms
- reader  
- adventure  
- classic  
- theme  
- explore  

---

# 📊 7. Visualizations

Generated charts:

- Top CountVectorizer terms  
- Top TF‑IDF terms  

Saved output:
```
../output/3-text-preprocessing-with-spaCy -- fig-01.png
```

---

# 🧪 8 Technologies Used

| Component     | Purpose                                      |
|---------------|----------------------------------------------|
| Pandas        | Fast text cleaning                           |
| spaCy         | Tokenization, lemmatization, stop‑word removal |
| scikit‑learn  | CountVectorizer, TF‑IDF Vectorizer           |
| Matplotlib    | Visualization                                |
| CSV Dataset   | Children’s book descriptions                 |

---

# 🚀 9. How to Run the Notebook

## Install dependencies
```bash
pip install -r requirements.txt
```

## Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

## Run Jupyter Notebook
```bash
jupyter notebook
```

---

# 📦 requirements.txt

```
pandas
numpy
matplotlib
spacy
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
scikit-learn
```

Optional pinned versions:
```
pandas>=2.0
numpy>=1.24
matplotlib>=3.8
spacy>=3.8
scikit-learn>=1.4
```
