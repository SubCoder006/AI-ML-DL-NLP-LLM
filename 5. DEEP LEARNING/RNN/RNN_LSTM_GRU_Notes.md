# NLP with Deep Learning: RNN, LSTM, GRU, Bidirectional RNN

## Contents
1. NLP in Deep Learning
2. RNN Architecture (RNN vs ANN)
3. Forward Propagation Through Time
4. Backward Propagation Through Time (BPTT)
5. Problems with RNN
6. Why LSTM?
7. LSTM Architecture and Gates
8. LSTM Training
9. LSTM Variants
10. GRU
11. Bidirectional RNN
12. Quick Revision and Interview Questions

---

## 1. NLP in Deep Learning

- **NLP** = making computers understand and generate human language.
- Text is **sequential data**: the order of words matters.
  - "Dog bites man" and "Man bites dog" have the same words but different meanings.
- Bag of Words and TF-IDF mostly **throw away word order**.
- Deep learning sequence models read words in order and keep a memory of what came before.

**Pipeline**

```
Raw text -> Tokenize -> Word to integer ID -> Padding -> Embedding -> RNN/LSTM/GRU -> Output
```

- **Padding:** makes all sentences in a batch the same length.
- **Embedding:** turns each word ID into a dense vector, so similar words get similar vectors.

**Types of sequence problems**

| Type | Example |
|---|---|
| One to one | Normal image classification (no sequence) |
| One to many | Image captioning, music generation |
| Many to one | Sentiment analysis, spam detection |
| Many to many (same length) | POS tagging, named entity recognition |
| Many to many (different length) | Machine translation, summarization |

---

## 2. RNN Architecture (RNN vs ANN)

**Analogy:** An ANN is like someone with no memory who judges each word alone. An RNN is like you reading a novel: you understand the current line because you remember the earlier ones.

| Point | ANN | RNN |
|---|---|---|
| Data flow | Input to output only | Has a loop back to itself |
| Memory | None | Hidden state |
| Word order | Lost, unless engineered into the input | Preserved |
| Input length | Fixed | Variable |
| Weights | Different for each layer | Same weights reused at every time step |

**The loop, unrolled over time**

```
        y1             y2             y3
         ^              ^              ^
h0 --> [RNN] --h1--> [RNN] --h2--> [RNN] --h3-->
         ^              ^              ^
         x1             x2             x3
```

- These are **not three different networks**. It is one network used three times.
- `h_t` (hidden state) = summary of everything seen so far.

---

## 3. Forward Propagation Through Time

**Formulas**

```
h_t = tanh(Wx · x_t + Wh · h_(t-1) + b_h)
y_t = activation(Wy · h_t + b_y)
```

| Symbol | Meaning |
|---|---|
| x_t | Input (word vector) at time t |
| h_(t-1) | Previous memory |
| Wx | Input to hidden weights |
| Wh | Hidden to hidden (memory) weights |
| Wy | Hidden to output weights |

**Steps for the sentence "food is good"**

1. Start with `h0 = 0` (empty memory).
2. Read "food": `h1 = tanh(Wx·x1 + Wh·h0 + b_h)`
3. Read "is": `h2 = tanh(Wx·x2 + Wh·h1 + b_h)`
4. Read "good": `h3 = tanh(Wx·x3 + Wh·h2 + b_h)`
5. Predict sentiment: `y = sigmoid(Wy·h3 + b_y)`
6. Compute the loss between `y` and the true label.

**Output activation:** sigmoid for binary, softmax for multi-class.

**Parameter count** (input size `d`, hidden size `h`):

```
Recurrent layer = h·d + h·h + h
```

Example: d = 100, h = 64 gives 6400 + 4096 + 64 = **10,560**. Sentence length does not change this.

---

## 4. Backward Propagation Through Time (BPTT)

- Goal: update the weights to reduce the loss.
- The error travels **backwards through every time step**.
- **Analogy:** Your final answer in a long calculation is wrong, so you trace back line by line to find which steps caused it.

**Update rule**

```
W_new = W_old - learning_rate · dL/dW
```

**Output weight (easy, no time dependency)**

```
dL/dWy = dL/dy · dy/dWy
```

**Hidden weight (depends on all time steps)**, for 3 words:

```
dL/dWh = dL/dy · dy/dh3 · dh3/dWh
       + dL/dy · dy/dh3 · dh3/dh2 · dh2/dWh
       + dL/dy · dy/dh3 · dh3/dh2 · dh2/dh1 · dh1/dWh
```

- `dL/dWx` has the same form, with `dWx` in place of `dWh`.
- On the right, each `dh_k/dWh` means the **direct** effect only, treating `h_(k-1)` as fixed.
- Older words need a **longer chain of multiplications**. This causes the problem in the next section.

---

## 5. Problems with RNN

### a) Vanishing gradient
- Each step back multiplies by roughly `tanh'(z) · Wh`.
- `tanh'` is at most 1 and usually smaller.
- If these factors are below 1, the product shrinks towards 0: `0.5^20 ≈ 0.000001`.
- Result: early words barely affect learning.
- This is called the **long-term dependency problem**.

**Example:** "I grew up in **France**, ... (30 words) ... so I speak fluent ___"
A simple RNN tends to forget "France".

### b) Exploding gradient
- If the factors are above 1: `1.5^20 ≈ 3325`.
- Weights jump wildly and the loss may become `NaN`.
- **Fix:** gradient clipping.

### c) Slow training
- Step t needs step t-1, so time steps cannot run in parallel.

---

## 6. Why LSTM?

- **LSTM = Long Short-Term Memory.**
- A simple RNN rewrites its memory completely at every step.
- LSTM **chooses** what to forget, what to add and what to show.

**Analogy:** A simple RNN is a tiny whiteboard that gets rewritten each time. An LSTM is a notebook: you strike out useless points, add important ones, and read out only what is needed now.

---

## 7. LSTM Architecture and Gates

**Two kinds of memory**

| Memory | Name | Role |
|---|---|---|
| C_t | Cell state | Long-term memory (a conveyor belt running through time) |
| h_t | Hidden state | Short-term memory and output |

**What is a gate?**
- A small neural layer with **sigmoid** output between 0 and 1.
- 0 = block everything, 1 = let everything pass.
- Think of it as a **tap** controlling water flow.

**Notation:** `[h_(t-1), x_t]` = the two vectors joined. `⊙` = element-wise multiplication.

### 7.1 Forget gate: "What should I remove?"

```
f_t = sigmoid(Wf · [h_(t-1), x_t] + bf)
```

- Applied to the old cell state: `f_t ⊙ C_(t-1)`
- Example: "Riya is a doctor. **Arjun** is..." When the subject changes, details about Riya (such as gender) can be dropped.

### 7.2 Input gate and candidate memory: "What should I add?"

```
i_t   = sigmoid(Wi · [h_(t-1), x_t] + bi)     # how much to add
C~_t  = tanh(Wc · [h_(t-1), x_t] + bc)        # what could be added
```

- `C~_t` is the **draft** of new information.
- `i_t` decides how much of the draft is saved.

### 7.3 Cell state update

```
C_t = f_t ⊙ C_(t-1) + i_t ⊙ C~_t
      (keep old)      (add new)
```

**Tiny example** (one value):
`C_(t-1) = 10`, `f = 0.5`, `i = 0.8`, `C~ = 1`
`C_t = 0.5×10 + 0.8×1 = 5.8`

### 7.4 Output gate: "What should I show now?"

```
o_t = sigmoid(Wo · [h_(t-1), x_t] + bo)
h_t = o_t ⊙ tanh(C_t)
```

- The cell may hold many facts, but only the relevant part is passed out.

### Summary

| Gate | Question | Activation |
|---|---|---|
| Forget | What to erase? | sigmoid |
| Input | How much new info to save? | sigmoid |
| Candidate (not a gate) | What is the new info? | tanh |
| Output | What to reveal? | sigmoid |

---

## 8. LSTM Training

1. Forward pass through all time steps, computing gates, `C_t` and `h_t`.
2. Compute the loss.
3. Backpropagate through time.
4. Update `Wf, Wi, Wc, Wo`, the output weights and all biases.

**Why gradients survive better**
- The cell state is updated mainly by **addition**.
- Along the direct cell-state path, `dC_t/dC_(t-1) = f_t`.
- If `f_t` is close to 1, the gradient passes back almost unchanged.
- LSTM **reduces** vanishing gradients but does not fully remove them. Exploding gradients can still happen, so clipping is still useful.

**Parameter count**

```
LSTM = 4 × (h·d + h·h + h)
```

Example: d = 100, h = 64 gives 4 × 10,560 = **42,240**.

**Keras example** (sentiment analysis)

```python
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential([
    Input(shape=(200,)),                 # 200 word IDs per review
    Embedding(input_dim=10000, output_dim=100),
    LSTM(64),                            # try SimpleRNN(64) or GRU(64) too
    Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
```

---

## 9. Variants of LSTM

| Variant | Idea |
|---|---|
| Peephole LSTM | Gates can also look at the cell state |
| Coupled gates | `i_t = 1 - f_t`: add new info only where old info is erased |
| GRU | Merges cell and hidden state, uses fewer gates |
| Bidirectional LSTM | Reads the sequence in both directions |
| Stacked LSTM | Several LSTM layers on top of each other |

---

## 10. GRU (Gated Recurrent Unit)

- A simpler version of LSTM.
- **No separate cell state**, only `h_t`.
- **2 gates:** update and reset.

**Formulas**

```
z_t  = sigmoid(Wz · [h_(t-1), x_t] + bz)         # update gate
r_t  = sigmoid(Wr · [h_(t-1), x_t] + br)         # reset gate
h~_t = tanh(Wh · [r_t ⊙ h_(t-1), x_t] + bh)      # candidate
h_t  = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h~_t          # final memory
```

- **Reset gate:** how much of the past to use while making the new candidate.
- **Update gate:** balance between old memory and new candidate.
- Some books and libraries swap `z_t` and `1 - z_t`. The idea is the same.

| Point | LSTM | GRU |
|---|---|---|
| Gates | 3 | 2 |
| Memory | C_t and h_t | h_t only |
| Parameters (textbook) | 4 × (h·d + h² + h) | 3 × (h·d + h² + h) |
| Speed | Slower | Faster |
| When to try | Long, complex sequences | Smaller data or limited compute |

- Neither is always better. Try both.
- Keras' default GRU has a few extra bias terms, so its count is slightly higher than the textbook one.

---

## 11. Bidirectional RNN

- A normal RNN only knows the **past**.
- Sometimes the **future words** are needed too.

**Example**
- "He said **Apple** is tasty."
- "He said **Apple** launched a new phone."

The words before "Apple" are identical. Only the later words tell fruit from company.

**Architecture**

```
Forward  : x1 -> x2 -> x3 -> x4
Backward : x1 <- x2 <- x3 <- x4

Output at t = activation(Wy · [h_forward_t, h_backward_t] + by)
```

- Two separate RNNs with **separate weights**.
- Their hidden states are usually **concatenated**.
- Recurrent parameters and hidden output size **double**.
- Works with RNN, LSTM or GRU.

```python
from tensorflow.keras.layers import Bidirectional, LSTM
Bidirectional(LSTM(64))   # output size = 128
```

| Good for | Not suitable for |
|---|---|
| Named entity recognition | Next word prediction |
| POS tagging | Live forecasting (e.g. stock prices) |
| Sentiment analysis | Real-time tasks where the future is not yet available |

---

## 12. Quick Revision

- **ANN:** no memory.
- **RNN:** has memory, but forgets long sequences.
- **LSTM:** cell state + 3 gates.
- **GRU:** 2 gates, lighter.
- **BiRNN:** past + future.

### Interview questions

1. **Why are weights shared in an RNN?** To handle any sequence length and learn patterns regardless of position.
2. **Why does vanishing gradient happen?** Repeated multiplication of small factors during BPTT.
3. **Why sigmoid in gates?** Its 0 to 1 output acts as "how much to let through".
4. **Why tanh for candidate memory?** Its -1 to 1 output lets values increase or decrease, centred at zero.
5. **LSTM vs GRU?** GRU is lighter and faster. LSTM has separate long-term memory and more control.
6. **Why did Transformers largely replace RNNs in NLP?** They process tokens in parallel during training and use attention to link distant words directly.
