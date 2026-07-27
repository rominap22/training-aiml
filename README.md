# House Price Prediction using Train/Test Split & Linear Regression

This project demonstrates how to use **sklearn's train_test_split** to split data into training and testing sets, then build a **Linear Regression** model to predict house prices based on area and age.

Based on concepts from [codebasics/py - train_test_split](https://github.com/codebasics/py/blob/master/ML/6_train_test_split/train_test_split.ipynb), adapted to a house prices dataset.

---

## Files

| File | Description |
|------|-------------|
| `train_test_split.ipynb` | Jupyter notebook walking through the full workflow |
| `houseprices.csv` | Dataset with 20 houses: Area (sqft), Age (years), and Price ($) |

---

## Dataset: houseprices.csv

20 rows with 3 columns:
- **Area(sqft)**: House size in square feet (1,100 – 3,500)
- **Age(yrs)**: How old the house is in years (1 – 40)
- **Price($)**: Sale price in dollars ($150k – $710k)

The relationships are intuitive:
- Bigger area → higher price
- Older house → lower price

---

## Concepts Explained

### 1. What is Train/Test Split?

You split your data into two groups:
- **Training set** (e.g. 80%): The model learns from this data
- **Test set** (e.g. 20%): Used to check if the model actually learned the pattern, using data it has never seen

Think of it like studying for a test:
- `X_train` + `y_train` = study material (questions + answer key)
- `X_test` = exam questions
- `y_test` = exam answer key (used to grade the model after it answers)

### 2. What are X and y?

- **X** = input features (what the model uses to make predictions). In our case: Area and Age.
- **y** = target (what we want to predict). In our case: Price.

### 3. What does `random_state` do?

Before splitting, sklearn **shuffles** the data randomly to decide which rows go to training vs testing. `random_state=10` locks in a specific shuffle so you get the **same split every time** you run the code.

The number 10 itself is arbitrary — it's just a label for one particular shuffle pattern. `random_state=42` would give a different (but equally valid) consistent shuffle.

**Why do we need it?** Without it, every run produces a different split → different rows in the test set → different model scores. This makes it hard to debug or share reproducible results.

**Why would scores differ if the 80/20 ratio stays the same?** Because *which specific rows* end up in the test set changes. If the test set happens to contain easy-to-predict houses, the score looks great. If it gets outliers, the score looks worse. Same model, same data, different score — just because of which rows landed where.

### 4. How does the shuffle actually work? (Fisher-Yates Algorithm)

Under the hood, `random_state` seeds a pseudorandom number generator that performs a **Fisher-Yates shuffle**:

1. Start with row indices: `[0, 1, 2, 3, 4, ..., 19]`
2. The seed (e.g. 10) initializes a math formula that generates a sequence of numbers that *look* random but are always the same for that seed
3. Those numbers are used to shuffle via repeated swaps

**Example walkthrough** with indices `[0, 1, 2, 3, 4]` and random sequence `7, 3, 12, 9, 2...`:

| Iteration | Position | Random # | Modulo | Swap | Result |
|-----------|----------|----------|--------|------|--------|
| 1 | 4 (last) | 7 | 7 % 5 = 2 | pos 4 ↔ pos 2 | `[0, 1, 4, 3, 2]` |
| 2 | 3 | 3 | 3 % 4 = 3 | pos 3 ↔ pos 3 (no change) | `[0, 1, 4, 3, 2]` |
| 3 | 2 | 12 | 12 % 3 = 0 | pos 2 ↔ pos 0 | `[4, 1, 0, 3, 2]` |
| ... | ... | ... | ... | ... | ... |

After all swaps, the final shuffled order is sliced:
- **First 80%** → training rows
- **Last 20%** → test rows

Different seed → different random sequence → different swaps → different final order → different rows in test set.

### 5. What does `clf.fit(X_train, y_train)` do?

It teaches the model the relationship between inputs and outputs. You pass **both**:
- `X_train` — area and age (inputs)
- `y_train` — the actual prices (correct answers)

The model finds the best formula like: `price = (A × area) + (B × age) + C` that fits those training examples as closely as possible.

**How does it find A, B, and C?**

It uses a method called Ordinary Least Squares (OLS):
1. For each training house, plug its area and age into the formula to get a predicted price
2. Measure how far off each prediction is from the actual price
3. Square those errors (so negatives don't cancel out positives) and add them all up
4. Find the A, B, and C that make that total squared error as small as possible

It does this in one shot using matrix math. Think of it as drawing the "best fit plane" through all 16 data points in 3D space (area, age, price). The plane that sits closest to all the points gives you A, B, and C.

### 6. What does `clf.predict(X_test)` output?

An array of **predicted prices** for the test houses. For example:
```
[722924, 529139, 550982, 256223]
```
These are what the model *thinks* the prices should be, based on the formula it learned from training data.

### 7. What does `clf.score(X_test, y_test)` return?

The **R² score** — a single number between 0 and 1 (can go negative) that answers: "How much better is my model than just guessing the average price every time?"

**Formula:**
```
R² = 1 - (sum of (actual - predicted)²) / (sum of (actual - mean)²)
```

- **Top** (numerator): How far off your model's predictions are from actual values
- **Bottom** (denominator): How far off you'd be if you just guessed the mean price every time

**Interpreting the score:**

| Score | Meaning |
|-------|---------|
| 1.0 | Perfect — every prediction exactly matches reality |
| 0.5–0.99 | Good — model is much better than guessing the average |
| 0.0 | Model is no better than just guessing the mean every time |
| Negative | Model is *worse* than guessing the mean |

**Our score (~0.984)** means the model explains 98.4% of the variation in house prices — predictions are very close to actual values.

**Concrete calculation with our data:**
```
Actual prices:    [710000, 510000, 520000, 265000]
Predicted prices: [722924, 529139, 550982, 256223]
Mean of training: 366250

Top:    (710k-722k)² + (510k-529k)² + (520k-550k)² + (265k-256k)² = 1.57 billion
Bottom: (710k-366k)² + (510k-366k)² + (520k-366k)² + (265k-366k)² = 172.7 billion

R² = 1 - 1.57B / 172.7B = 1 - 0.009 = 0.984
```

The top is tiny compared to the bottom → model's errors are way smaller than just guessing the average.

### 8. Jupyter notebook quirks

- **`%matplotlib inline`**: A "magic command" that tells Jupyter to display plots directly below the cell instead of opening a separate window.
- **`Text(0, 0.5, 'Price ($)')`**: This is just the return value of `plt.ylabel(...)`. Jupyter automatically prints the result of the last line in a cell. It's not an error — just noise. The three parts mean: x-position (0 = left edge), y-position (0.5 = centered vertically), and the text content. Add a `;` at the end of the last line to suppress it.
- **Why only the y-label object shows**: Jupyter only displays the return value of the **last line**. `plt.xlabel(...)` still runs — its return value is just silently discarded.

---

## How to Run

1. Open `train_test_split.ipynb` in Jupyter
2. Run the first cell to install dependencies (`pip install pandas scikit-learn matplotlib`)
3. Run all cells sequentially
