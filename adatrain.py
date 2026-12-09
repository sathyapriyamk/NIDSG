import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Load your unbalanced dataset
data = pd.read_csv('data.csv')

# Separate features and labels
X = data.drop('Attack Type', axis=1)
y = data['Attack Type']

# Identify categorical columns (string) and numerical columns (float)
categorical_columns = X.select_dtypes(include=['object']).columns
numerical_columns = X.select_dtypes(include=['float64']).columns

# Preprocess categorical columns (e.g., apply Label Encoding)
for col in categorical_columns:
    label_encoder = LabelEncoder()
    X[col] = label_encoder.fit_transform(X[col])

# Initialize StandardScaler
scaler = StandardScaler()

# Preprocess numerical columns (e.g., apply Standardization)
X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

# Save the trained scaler
joblib.dump(scaler, 'scaler_model_adaboost.sav')

# Initialize SMOTE and Tomek Links
smote = SMOTE(sampling_strategy='minority')
tomek = TomekLinks(sampling_strategy='all')
smt = SMOTETomek(smote=smote, tomek=tomek)

# Apply SMOTE and TOMEK Links
X_resampled, y_resampled = smt.fit_resample(X, y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Initialize AdaBoost model with DecisionTreeClassifier as the base estimator
base_estimator = DecisionTreeClassifier(max_depth=1)  # Decision stump as weak classifier
model = AdaBoostClassifier(base_estimator=base_estimator, n_estimators=100, learning_rate=1.0)

# Train the model
model.fit(X_train, y_train)

# Evaluate the model's performance
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')

# Generate a classification report
class_report = classification_report(y_test, y_pred)
print("Classification Report:")
print(class_report)
with open('classification_report_adaboost.txt', 'w') as f:
    f.write(class_report)

# Generate a confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, y_pred).plot()
from sklearn.metrics import confusion_matrix



# Then display it visually
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()



# Save the trained AdaBoost model
joblib.dump(model, 'adaboost_model.pkl')
