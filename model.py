# Import the pandas library to work with datasets
import pandas as pd

# Load the CSV dataset into a DataFrame
df = pd.read_csv("data/employee_turnover.csv")

# Display the first 5 rows of the dataset
print(df.head())

# -------------------------------
# Separate Features (X) and Target (y)
# -------------------------------

# X contains all input features except the target column
X = df.drop("Employee_Turnover", axis=1)

# y contains the target variable (Employee_Turnover)
y = df["Employee_Turnover"]

# -------------------------------
# Split the Dataset
# -------------------------------

# Import train_test_split function
from sklearn.model_selection import train_test_split

# Split data into 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,                  # Features
    y,                  # Target
    test_size=0.20,     # 20% data for testing
    random_state=42     # Makes the split reproducible
)

# -------------------------------
# Baseline Logistic Regression
# -------------------------------

# Import Logistic Regression algorithm
from sklearn.linear_model import LogisticRegression

# Create a basic Logistic Regression model
lr = LogisticRegression(max_iter=200)

# Train the model using training data
lr.fit(X_train, y_train)

# -------------------------------
# Logistic Regression with L1 Regularization (Lasso)
# -------------------------------

# Create Logistic Regression model with L1 Regularization
lasso = LogisticRegression(
    penalty="l1",       # Use L1 Regularization
    solver="liblinear", # Solver that supports L1 penalty
    C=0.5               # Regularization strength (smaller C = stronger regularization)
)

# Train the L1 model
lasso.fit(X_train, y_train)

# -------------------------------
# Logistic Regression with L2 Regularization (Ridge)
# -------------------------------

# Create Logistic Regression model with L2 Regularization
ridge = LogisticRegression(
    penalty="l2",       # Use L2 Regularization
    C=1,                # Regularization strength
    max_iter=200        # Maximum number of iterations
)

# Train the L2 model
ridge.fit(X_train, y_train)

# -------------------------------
# Model Evaluation
# -------------------------------

# Import evaluation metrics
from sklearn.metrics import accuracy_score, classification_report

# Store all models in a dictionary
models = {
    "Baseline": lr,
    "Lasso (L1)": lasso,
    "Ridge (L2)": ridge
}

# Evaluate each model one by one
for name, model in models.items():

    # Predict employee turnover on test data
    y_pred = model.predict(X_test)

    # Print model name
    print(f"\n{name}")

    # Print Accuracy
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # Print Precision, Recall, F1-Score, and Support
    print(classification_report(y_test, y_pred))