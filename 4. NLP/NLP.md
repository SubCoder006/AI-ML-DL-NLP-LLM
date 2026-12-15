# NLP for Machine Learning

## Roadmap & Basics
- **NLP**: making machines understand/process human language. Uses: chatbots, sentiment analysis, spam filter, translation, NER, search.
- **Corpus** = all text | **Document** = one text unit | **Vocabulary** = unique words | **Token** = word/sub-word/char piece.
- **Tokenization**: split text into tokens (sentence → `sent_tokenize`, word → `word_tokenize`).

## Text Preprocessing (NLTK)
| Step | Idea | Pros / Cons |
|---|---|---|
| **Lowercase + remove punctuation/digits** | Normalize text | Simple, fast |
| **Stemming** | Chop suffix → root (`history → histori`) | Fast; root may be meaningless |
| **Lemmatization** | Dictionary-based base form (`went → go`) | Real words; slower |
| **Stopwords** | Remove `is, the, an…` | Less noise; careful with *not* (negation) |

```python
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
PorterStemmer().stem("going")               # go
WordNetLemmatizer().lemmatize("went", "v")  # go
words = [w for w in tokens if w not in stopwords.words("english")]
```

- **POS Tagging**: label each word (noun, verb, adj…) → `nltk.pos_tag(tokens)`
- **NER**: find entities (person, org, place, date) → `nltk.ne_chunk(tagged)`

## Text → Numbers (Vectorization)

### One Hot Encoding (OHE)
- Each word = vector of size |V| with a single 1.
- ✅ Simple, easy  ❌ Sparse, huge size, no semantic meaning, variable length docs, OOV problem.

### Bag of Words (BOW)
- Count word frequency per document; word order ignored.
```python
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000, binary=False, ngram_range=(1,1))
X = cv.fit_transform(corpus).toarray()
```
- ✅ Simple, fixed size input  ❌ Sparse, no order/semantics, all words equal weight, OOV ignored.

### N-Grams
- Group of **n** consecutive words: unigram (1), bigram (2), trigram (3).
- Captures some context: `"not good"` as a bigram. Set `ngram_range=(1,2)`.

### TF-IDF
$$TF = \frac{\text{count of term in doc}}{\text{total terms in doc}}, \quad IDF = \log\frac{N}{\text{docs containing term}}$$
$$TF\text{-}IDF = TF \times IDF$$
- Frequent in one doc but rare across corpus → **high weight**.
- ✅ Gives importance to rare useful words  ❌ Sparse, no semantics, no word order.
```python
from sklearn.feature_extraction.text import TfidfVectorizer
tf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tf.fit_transform(corpus)
```

## Word Embeddings
- **Dense, low-dim vectors** (e.g. 100–300) capturing meaning; similar words → close vectors.
- Classic: `king − man + woman ≈ queen`.

### Word2Vec (shallow neural network, 1 hidden layer)
| | **CBOW** | **Skip-Gram** |
|---|---|---|
| Input → Output | Context words → centre word | Centre word → context words |
| Speed | Faster | Slower |
| Best for | Large data, frequent words | Small data, rare words |

- **Window size** = how many neighbours count as context.
- Hidden layer weights = the word vectors (**vector size** = #hidden neurons).
- ✅ Captures semantics, dense, small dimensions, similarity works.
- ❌ One vector per word (no context/polysemy), OOV problem.

### Avg Word2Vec
- Doc vector = **mean of all word vectors** in the doc → fixed length input for any ML model.
$$\text{doc vec} = \frac{1}{n}\sum_{i=1}^{n} w_i$$

```python
from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=100, window=5, min_count=2, sg=0)  # sg=1 → Skip-Gram
model.wv["king"]                     # vector
model.wv.most_similar("king")        # similar words

import numpy as np
def avg_w2v(words):
    v = [model.wv[w] for w in words if w in model.wv]
    return np.mean(v, axis=0) if v else np.zeros(100)
```

## Projects
- **Spam/Ham**: clean text → BOW or TF-IDF → `MultinomialNB` → accuracy, confusion matrix, F1.
- **Text classification with Word2Vec + AvgWord2Vec**: tokenize → train/load W2V → average → `RandomForest` / `LogReg`.
- **Kindle Review Sentiment**: rating > 3 → positive, else negative; compare BOW vs TF-IDF vs AvgW2V.

## Best Practices (ML Problems)
- Always **split data first**, fit vectorizer on **train only** (avoid leakage).
- Start with a **simple baseline** (BOW + NB / LogReg), then improve.
- Handle **class imbalance** (SMOTE / class weights); judge with **F1 / precision / recall**, not just accuracy.
- Use **cross-validation** and **hyperparameter tuning** (GridSearchCV).

## Quick Comparison
| Method | Type | Semantics | Order | Dim |
|---|---|---|---|---|
| OHE | Sparse | ❌ | ❌ | Very high |
| BOW | Sparse | ❌ | ❌ | High |
| N-gram | Sparse | Partial | Partial | Higher |
| TF-IDF | Sparse | ❌ | ❌ | High |
| Word2Vec / AvgW2V | Dense | ✅ | ❌ | Low (100–300) |
