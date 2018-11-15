## General Terms

loss function
: computes the error on a particular example

cost function
: computes the average error across dataset (i.e. the cost of your model)

$f$
: the output of the network (after softmax function)

$z$
: the logits (i.e. the output of the network before the softmax function)

## Loss functions

**Loss Functions**
 - **Contrastive Loss** - ?
 - **Cross Entropy Loss** - Used with Softmax classifier. Implemented as $1 - p$ where $p$ is the predicted probability of the target class.
 - **Focal Loss** - To overcome the class imbalance problem of cross entropy loss (wherein the easy-to-classify examples dominate the gradient). $L(p) = -(1-p)^\gamma log(p)$. Thus, hard-to-classify examples get more weight. $\gamma$ is a tunable parameter.
 - **Hinge Loss**
 - **Ranking Loss** - The likelihood of class `k` for the input, minus the likelihood of the most likely non-`k` class.
- **Triplet Loss** - The distance between objects A and B should be less than the distance between objects A and C.

### Cross-entropy Loss [notes](https://cs231n.github.io/linear-classify/)

For use in a **softmax classifier**. Interprets scores from $f$ as log probabilities. Generalization of a binary logistic regression classifier's loss.

$L_i = - log(\frac{e^{f_{y_i}}}{\sum_j e^{f_{y_j}}})$

Interpretation: $e$ to the score for the true class, divided by the sum of all classes as powers of $e$. This pushes the score for the true class infinitely upward and the scores for the false classes infinitely downward.

### Logistic Regression [vid](https://www.coursera.org/lecture/neural-networks-deep-learning/logistic-regression-cost-function-yWaRd)

After a sigmoid activation, s.t. $\hat{y} \in [0,1]$: $L(\hat{y},y) = -[y\ log\ \hat{y} + (1-y)\ log\ \hat{y}]$
- $y=1 \rarr L$ wants $\hat{y}$ to be large
- $y=0 \rarr L$ wants $\hat{y}$ to be small

### Hinge Loss [notes](https://cs231n.github.io/linear-classify/)

For use with an **SVM classifier**.

$L_i = \sum_{j \ne y_i} max(0, s_j-s_{y_i} + \Delta)$

$L$ wants the score for incorrect classes to be lower than the score for the correct class by at least some margin $\Delta$.
We don't care what the scores are on an arbitrary scale; in every case we just compare score for gt class against score for each other class.

### Softmax Classifier
*See "cross-entropy loss"*. The binary Logistic Regression classifier generalized to multiple classes.

### SVM Classifier (Multiclass Support Vector Machine)
*See "hinge loss"*

## SVM vs Softmax

- SVM's loss function encourages the correct class to have a score higher by a given margin than all other class scores.
	- The scores are interpreted as class scores.
- Softmax's loss function encourages the score of the gt class to be high.
	- The scores are interpreted as log probabilities for each class.