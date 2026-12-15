# Deep Learning — Compact Notes

**Scope:** 
**Purpose:** Concise revision notes with key concepts, comparisons and formulas.

**Notation:** $x$ = input, $w$ = weight, $b$ = bias, $z$ = pre-activation, $a$ = activation, $y$ = target, $\hat{y}$ = prediction, $\eta$ = learning rate.

---

## 1. Introduction to Deep Learning

**Machine Learning (ML)** enables systems to learn patterns from data and make predictions without explicitly programming every rule.

**Deep Learning (DL)** is a subfield of ML that uses neural networks with multiple layers to learn hierarchical representations.

### Why deep learning became popular

- Large datasets became available.
- GPUs made parallel computation practical.
- Improved architectures, activation functions and optimisers made deeper networks easier to train.
- DL performs well on unstructured data such as images, audio and text.

### Advantages

- Learns useful features automatically.
- Models complex, nonlinear relationships.
- Can achieve strong performance with sufficient data and computation.

### Limitations

- Often requires large datasets and substantial computation.
- Training and tuning can be expensive.
- Models may be difficult to interpret.
- Can overfit or learn biases in the training data.

---

## 2. Perceptron

A perceptron is a simple artificial neuron used as a binary linear classifier.

For inputs $x_1, x_2, \dots, x_n$:

$$
z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^{T}\mathbf{x} + b
$$

For a step activation:

$$
\hat{y} =
\begin{cases}
1, & z \geq 0 \\
0, & z < 0
\end{cases}
$$

### Perceptron learning rule

$$
w_i \leftarrow w_i + \eta (y-\hat{y}) x_i
$$

$$
b \leftarrow b + \eta (y-\hat{y})
$$

- Correct prediction: weights remain unchanged.
- Incorrect prediction: weights and bias are adjusted.
- A single perceptron can solve only linearly separable problems.
- It cannot represent XOR because XOR is not linearly separable.

---

## 3. Artificial Neural Network (ANN)

An ANN consists of interconnected artificial neurons arranged in layers.

- **Input layer:** Receives input features.
- **Hidden layers:** Learn intermediate representations.
- **Output layer:** Produces the prediction.

For neuron $j$:

$$
z_j = \sum_i w_{ij} a_i + b_j
$$

$$
a_j = f(z_j)
$$

Here, $f$ is the activation function.

### Forward propagation

Forward propagation passes input through the network, layer by layer, to calculate the prediction.

For layer $l$:

$$
Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}
$$

$$
A^{[l]} = f^{[l]}\big(Z^{[l]}\big)
$$

The output is compared with the target using a loss function.

---

## 4. Backpropagation and Weight Update

Backpropagation calculates gradients that indicate how each weight and bias contributes to prediction error. It uses the chain rule to propagate gradients from the output layer towards earlier layers.

### Training cycle

1. Initialise weights and biases.
2. Perform forward propagation.
3. Calculate the loss.
4. Apply backpropagation to calculate gradients.
5. Update parameters using an optimiser.
6. Repeat over batches and epochs.

### Gradient descent update

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
$$

$$
b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

- $L$: loss function
- $\eta$: learning rate
- The negative sign moves parameters in the direction that reduces loss.

### Chain rule

If $y = f(u)$ and $u = g(x)$:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

Backpropagation applies this rule repeatedly along the computational graph.

---

## 5. Vanishing Gradient Problem

During backpropagation, gradients are repeatedly multiplied by derivatives of activation functions.

If these derivatives are mostly small (less than 1 in magnitude), the gradient can shrink exponentially as it moves towards earlier layers.

### Effects

- Early layers learn very slowly or stop learning effectively.
- Training deep networks becomes difficult.
- Commonly associated with sigmoid and tanh in deep networks.

### Common remedies

- Use ReLU-family activations where appropriate.
- Use suitable weight initialisation.
- Use batch normalisation or residual connections where appropriate.
- Use gated architectures such as LSTM/GRU for relevant sequence tasks.

---

## 6. Activation Functions

An activation function transforms a neuron's weighted input. Nonlinear activations allow a network to learn nonlinear relationships.

Let $z$ be the pre-activation value.

### 6.1 Sigmoid

$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

$$
\sigma'(z) = \sigma(z)\big(1-\sigma(z)\big)
$$

- Output range: $(0, 1)$.
- Commonly used for a binary-classification output.
- Not zero-centred; can cause vanishing gradients in deep networks.

### 6.2 Tanh

$$
\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}
$$

$$
\tanh'(z) = 1 - \tanh^2(z)
$$

- Output range: $(-1, 1)$.
- Zero-centred, unlike sigmoid.
- Can still suffer from vanishing gradients for large positive or negative inputs.

### 6.3 ReLU

$$
\operatorname{ReLU}(z) = \max(0, z)
$$

$$
\operatorname{ReLU}'(z) =
\begin{cases}
0, & z < 0 \\
1, & z > 0
\end{cases}
$$

- Simple and computationally efficient.
- Helps reduce vanishing gradients for positive inputs.
- Can cause **dying ReLU**: a neuron may remain inactive if it continually receives negative inputs.
- Derivative at exactly zero is implementation-dependent.

### 6.4 Leaky ReLU

$$
f(z) =
\begin{cases}
z, & z > 0 \\
\alpha z, & z \leq 0
\end{cases}
$$

- $\alpha$ is a small positive constant, often 0.01.
- Allows a small gradient for negative inputs.
- Reduces the risk of dying ReLU.

### 6.5 Parametric ReLU (PReLU)

$$
f(z) =
\begin{cases}
z, & z > 0 \\
\alpha z, & z \leq 0
\end{cases}
$$

- Same form as Leaky ReLU.
- **Difference:** $\alpha$ is learned during training rather than fixed.

### 6.6 ELU (Exponential Linear Unit)

$$
f(z) =
\begin{cases}
z, & z > 0 \\
\alpha (e^z - 1), & z \leq 0
\end{cases}
$$

- Has a smooth negative region and negative outputs.
- Can produce activations closer to zero-centred.
- More computationally expensive than ReLU because of the exponential.

### 6.7 Softmax

Used mainly in the output layer for mutually exclusive multiclass classification.

$$
\operatorname{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

- Converts $K$ logits into values between 0 and 1.
- Output probabilities sum to 1.
- The predicted class is usually the class with the highest probability.

### Which activation should be used?

| Situation | Common choice |
|---|---|
| Hidden layers in a basic deep network | ReLU |
| Dying ReLU concern | Leaky ReLU or PReLU |
| Smooth negative region desired | ELU |
| Binary-classification output | Sigmoid |
| Mutually exclusive multiclass output | Softmax |
| Some recurrent networks | Tanh |

> No activation is best for every task; the choice depends on the architecture and data.

---

## 7. Loss Functions and Cost Function

A **loss function** measures prediction error for an example or batch. A **cost/objective function** commonly refers to the average loss over the training set, possibly with regularisation.

For $m$ examples:

$$
J(\theta) = \frac{1}{m} \sum_{i=1}^{m} L\big(y^{(i)}, \hat{y}^{(i)}\big)
$$

### 7.1 Regression loss

**Mean Squared Error (MSE):**

$$
MSE = \frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2
$$

- Penalises large errors strongly because errors are squared.
- Common for regression.

**Mean Absolute Error (MAE):**

$$
MAE = \frac{1}{m} \sum_{i=1}^{m} |y_i - \hat{y}_i|
$$

- Less sensitive to outliers than MSE.
- Penalises errors linearly.

### 7.2 Binary classification loss

**Binary Cross-Entropy (BCE):**

$$
L = -\big[\, y \log(\hat{y}) + (1-y)\log(1-\hat{y}) \,\big]
$$

- Used for binary classification with a sigmoid probability output.
- Strongly penalises confident incorrect predictions.

### 7.3 Multiclass classification loss

**Categorical Cross-Entropy:**

$$
L = -\sum_{k=1}^{K} y_k \log(\hat{y}_k)
$$

- Commonly used with one-hot targets and softmax output.

**Sparse Categorical Cross-Entropy:**

$$
L = -\log(\hat{y}_c)
$$

- Used when the target is a class index $c$, rather than a one-hot vector.
- Equivalent in meaning to categorical cross-entropy for the same class.

### Which loss should be used?

| Task | Common loss |
|---|---|
| Regression | MSE or MAE |
| Binary classification | Binary cross-entropy |
| Multiclass, one-hot target | Categorical cross-entropy |
| Multiclass, integer class label | Sparse categorical cross-entropy |

---

## 8. Gradient Descent Optimisers

An optimiser updates model parameters using calculated gradients to minimise the loss.

### 8.1 Batch Gradient Descent

Uses the entire training dataset to calculate one gradient update.

$$
\theta \leftarrow \theta - \eta \nabla_{\theta} J(\theta)
$$

- Stable gradient estimate.
- One update requires processing the full dataset.
- Can be slow and memory-intensive for large datasets.

### 8.2 Stochastic Gradient Descent (SGD)

Updates parameters using one training example at a time.

$$
\theta \leftarrow \theta - \eta \nabla_{\theta} L_i(\theta)
$$

- Frequent updates and low memory requirement.
- Noisy updates; loss may fluctuate.

### 8.3 Mini-batch SGD

Uses a small batch of $B$ examples for each update.

$$
g_t = \frac{1}{B} \sum_{i=1}^{B} \nabla_{\theta} L_i(\theta)
$$

$$
\theta \leftarrow \theta - \eta g_t
$$

- Combines efficient vectorised computation with frequent updates.
- Common default approach for neural-network training.

### 8.4 SGD with Momentum

Momentum maintains a moving direction based on past gradients.

$$
v_t = \beta v_{t-1} + g_t
$$

$$
\theta_t = \theta_{t-1} - \eta v_t
$$

- $\beta$ controls the contribution of previous updates.
- Helps accelerate movement in consistent directions and reduce oscillations.

### 8.5 Adagrad

Adapts the learning rate separately for each parameter using accumulated squared gradients.

$$
G_t = G_{t-1} + g_t^2
$$

$$
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t} + \epsilon} g_t
$$

- Useful for sparse features/gradients.
- Learning rates continually decrease and may become excessively small.

### 8.6 RMSProp

Uses an exponentially weighted average of squared gradients.

$$
s_t = \beta s_{t-1} + (1-\beta) g_t^2
$$

$$
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{s_t} + \epsilon} g_t
$$

- Addresses Adagrad's continuously shrinking learning rate.
- Adapts the learning rate for each parameter.

### 8.7 Adam (Adaptive Moment Estimation)

Combines momentum (first moment) and RMSProp-like scaling (second moment).

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

Bias correction:

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

Update:

$$
\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

- Works well across many practical deep-learning tasks.
- Often a good starting optimiser.
- Still requires learning-rate and other hyperparameter tuning.

### Optimiser comparison

| Optimiser | Main idea | Limitation / note |
|---|---|---|
| Batch GD | Full dataset per update | Expensive updates |
| SGD | One example per update | Noisy updates |
| Mini-batch SGD | Small batch per update | Batch size must be chosen |
| Momentum | Accumulates gradient direction | Adds a momentum hyperparameter |
| Adagrad | Accumulates squared gradients | Learning rate can shrink too much |
| RMSProp | Moving average of squared gradients | Requires decay-rate choice |
| Adam | First + second moment estimates | Not automatically best for every task |

---

## 9. Exploding Gradient Problem

The exploding gradient problem occurs when gradients grow excessively during backpropagation, often due to repeated multiplication by large derivatives or unstable recurrent computations.

### Effects

- Very large parameter updates.
- Unstable training and rapidly increasing loss.
- Numerical overflow (`NaN` or `Inf`) may occur.

### Remedies

- Gradient clipping.
- Suitable weight initialisation.
- Lower learning rate.
- Normalisation and stable architectures where appropriate.

### Gradient clipping by norm

For gradient $g$ and threshold $c$:

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|}\right)
$$

This limits the gradient norm without changing its direction when clipping is applied.

---

## 10. Weight Initialisation Techniques

Weight initialisation sets starting values of network weights before training. Good initialisation helps maintain reasonable activation and gradient scales across layers.

### Common techniques

**Zero initialisation**

- Setting every weight to zero is unsuitable for hidden layers.
- Neurons in the same layer receive identical gradients and remain symmetric, learning the same features.
- Biases can often be initialised to zero.

**Random initialisation**

- Breaks symmetry between neurons.
- Values should be scaled appropriately; arbitrary large or small values can make training unstable or slow.

**Xavier / Glorot initialisation**

- Common for sigmoid/tanh-like activations.
- Aims to preserve activation and gradient variance across layers.

For fan-in $n_{in}$ and fan-out $n_{out}$, a common uniform form is:

$$
W \sim U\left( -\sqrt{\frac{6}{n_{in}+n_{out}}},\ \sqrt{\frac{6}{n_{in}+n_{out}}} \right)
$$

**He / Kaiming initialisation**

- Common for ReLU and related activations.
- Accounts for the fact that ReLU sets negative activations to zero.

A common normal form:

$$
W \sim \mathcal{N}\left(0,\ \frac{2}{n_{in}}\right)
$$

---

## 11. Dropout Layers

Dropout is a regularisation technique that randomly sets a fraction of neuron outputs to zero during training.

If dropout rate is $p$, each unit is dropped with probability $p$.

- Reduces co-adaptation between neurons.
- Helps reduce overfitting.
- Active during training and disabled during inference.
- In **inverted dropout**, retained activations are scaled during training so no extra scaling is needed at inference.

$$
\tilde{a}_i = \frac{r_i a_i}{1-p}, \qquad r_i \sim \operatorname{Bernoulli}(1-p)
$$

---

# Convolutional Neural Networks (CNN)

## 12. CNN Introduction

A **Convolutional Neural Network (CNN)** is a neural network designed especially for grid-like data such as images.

- Learns spatial features such as edges, textures, shapes and object parts.
- Uses local connections and shared filters.
- Usually requires fewer parameters than a fully connected network on raw images.

### Human brain vs CNN — basic analogy

- Biological vision processes visual information through hierarchical stages.
- CNNs also learn hierarchical visual features: early layers often detect simple patterns, while deeper layers combine them into more complex patterns.
- This is an analogy, not an exact model of how the human brain works.

---

## 13. Images and RGB Representation

A grayscale image is represented by a 2D matrix:

$$
H \times W
$$

An RGB image has three channels:

$$
H \times W \times 3
$$

- **R:** Red channel
- **G:** Green channel
- **B:** Blue channel

For 8-bit images, each channel commonly ranges from 0 to 255.

Pixel normalisation:

$$
x_{norm} = \frac{x}{255}
$$

This maps 8-bit pixel values to $[0, 1]$.

---

## 14. Convolution Operation

A convolution filter/kernel is a small matrix that slides across an input image to produce a feature map.

- Different filters learn different patterns, such as edges or textures.
- The same filter weights are reused at different spatial locations; this is **weight sharing**.
- A CNN learns filter values during training.

For a 2D input $X$, kernel $K$, stride 1 and no padding:

$$
Y(i,j) = \sum_m \sum_n X(i+m,\, j+n)\, K(m,n)
$$

Deep-learning libraries commonly implement cross-correlation (the kernel is not flipped), though it is conventionally called convolution.

### Output size

For input size $N$, kernel size $F$, padding $P$, and stride $S$:

$$
N_{out} = \left\lfloor \frac{N - F + 2P}{S} \right\rfloor + 1
$$

Apply the formula independently to height and width.

---

## 15. Padding in CNN

Padding adds values (commonly zeros) around the input border before convolution.

- **Valid padding:** No padding; output spatial dimensions generally decrease.
- **Same padding:** Padding is selected to preserve spatial dimensions when stride is 1.

For an odd kernel size $F$ and stride 1, common same padding is:

$$
P = \frac{F-1}{2}
$$

Padding controls output size and allows filters to process border pixels.

---

## 16. CNN vs ANN

| ANN / Fully Connected Network | CNN |
|---|---|
| Often connects each neuron to all outputs of the previous layer | Uses local receptive fields |
| Can have many parameters for large images | Weight sharing reduces parameters |
| Does not inherently preserve image locality | Exploits spatial structure |
| Useful for general feature vectors | Particularly effective for image/spatial data |

> CNNs are still neural networks; convolutional layers are specialised layers within a neural-network architecture.

---

## 17. Pooling Operations

Pooling reduces the spatial dimensions of feature maps and provides some tolerance to small shifts.

### Max pooling

Takes the maximum value from each pooling window.

$$
Y(i,j) = \max_{(m,n) \in \text{window}} X(m,n)
$$

- Retains the strongest activation in each region.
- Commonly used to reduce spatial size.

### Average pooling

Takes the average value from each pooling window.

$$
Y(i,j) = \frac{1}{F_h F_w} \sum_{m=1}^{F_h} \sum_{n=1}^{F_w} X(m,n)
$$

- Retains average regional information.
- Can smooth feature responses.

Pooling output dimensions follow the same spatial-size formula as convolution, using the pooling window as $F$.

---

## 18. Flattening and Fully Connected Layers

Flattening converts multidimensional feature maps into a one-dimensional vector.

For a feature map of shape $H \times W \times C$:

$$
N_{features} = H \cdot W \cdot C
$$

The flattened vector is passed to fully connected (dense) layers, which combine extracted features to make the final prediction.

Typical image-classification flow:

$$
\text{Input} \rightarrow \text{Convolution} \rightarrow \text{Activation} \rightarrow \text{Pooling} \rightarrow \text{Flatten} \rightarrow \text{Dense} \rightarrow \text{Output}
$$

A CNN may contain multiple convolution/activation/pooling blocks. Not every architecture uses flattening; some use global average pooling.

---

## 19. CNN Example with RGB Image

Suppose an input RGB image has shape:

$$
32 \times 32 \times 3
$$

A convolution layer uses 16 filters of size $3 \times 3$, stride 1 and valid padding:

$$
H_{out} = W_{out} = \left\lfloor \frac{32-3}{1} \right\rfloor + 1 = 30
$$

The output feature-map shape is:

$$
30 \times 30 \times 16
$$

If a $2 \times 2$ max-pooling layer uses stride 2 and valid padding:

$$
H_{out} = W_{out} = \left\lfloor \frac{30-2}{2} \right\rfloor + 1 = 15
$$

The pooled output shape is:

$$
15 \times 15 \times 16
$$

After flattening:

$$
15 \cdot 15 \cdot 16 = 3600
$$

So the dense layer receives a vector of **3600** features.

---

## Quick Revision: Essential Distinctions

| Concept | Remember |
|---|---|
| Perceptron | Single linear decision boundary |
| ANN | Network of interconnected neurons |
| Forward propagation | Computes prediction |
| Backpropagation | Computes gradients |
| Gradient descent | Updates parameters to reduce loss |
| Activation | Adds nonlinearity |
| Loss | Measures prediction error |
| Optimiser | Uses gradients to update parameters |
| Vanishing gradient | Gradients become too small |
| Exploding gradient | Gradients become too large |
| Initialisation | Chooses starting weights |
| Dropout | Randomly disables units during training |
| CNN | Learns spatial features using shared filters |
| Convolution | Extracts local patterns |
| Padding | Controls border handling/output size |
| Pooling | Reduces spatial dimensions |
| Flatten | Converts feature maps into a vector |
| Dense layer | Combines features for prediction |

---

## Important Formula Sheet

| Topic | Formula |
|---|---|
| Neuron | $z=\mathbf{w}^{T}\mathbf{x}+b,\quad a=f(z)$ |
| Perceptron update | $w_i\leftarrow w_i+\eta(y-\hat{y})x_i$ |
| Gradient descent | $\theta\leftarrow\theta-\eta\nabla_{\theta}J$ |
| Chain rule | $\frac{dy}{dx}=\frac{dy}{du}\frac{du}{dx}$ |
| Sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ |
| Tanh derivative | $1-\tanh^2(z)$ |
| ReLU | $\max(0,z)$ |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ |
| MSE | $\frac{1}{m}\sum_i(y_i-\hat{y}_i)^2$ |
| Binary cross-entropy | $-[y\log\hat{y}+(1-y)\log(1-\hat{y})]$ |
| Convolution output | $\left\lfloor\frac{N-F+2P}{S}\right\rfloor+1$ |
| Flatten size | $HWC$ |