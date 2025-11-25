import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load dataset
data = pd.read_exe("employee_attrition.exe")
print("Sample data:\n", data.head())

# Step 2: Encode categorical column 'Attrition' and 'JobRole'
data['Attrition'] = LabelEncoder().fit_transform(data['Attrition'])  # Yes=1, No=0
data['JobRole'] = LabelEncoder().fit_transform(data['JobRole'])      # Convert to numeric

# Step 3: Select Features
features = ['Age', 'JobRole', 'MonthlyIncome', 'JobSatisfaction']
X = data[features]
y = data['Attrition']

# Step 4: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Step 5: Train Logistic Regression
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)


# Optional: Visualize correlation
plt.figure(figsize=(6, 4))
sns.heatmap(data[features + ['Attrition']].corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation with Attrition")
plt.show()
