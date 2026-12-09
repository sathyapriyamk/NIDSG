import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from sklearn.multiclass import OneVsRestClassifier
import joblib
import matplotlib.pyplot as plt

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
joblib.dump(scaler, 'scaler_model.sav')

# Initialize SMOTE and Tomek Links
smote = SMOTE(sampling_strategy='minority')
tomek = TomekLinks(sampling_strategy='all')
smt = SMOTETomek(smote=smote, tomek=tomek)

# Apply SMOTE and TOMEK Links
X_resampled, y_resampled = smt.fit_resample(X, y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Initialize and train a KNN classifier with OneVsRest
knn_classifier_ovr = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=1))
knn_classifier_ovr.fit(X_train, y_train)

# Make predictions on the test data
y_pred_ovr = knn_classifier_ovr.predict(X_test)

# Evaluate the model's performance
accuracy = accuracy_score(y_test, y_pred_ovr)
print(f'Accuracy: {accuracy}')

# Generate a classification report and save as a text file
class_report = classification_report(y_test, y_pred_ovr)
print("Classification Report:")
print(class_report)
with open('classification_report.txt', 'w') as f:
    f.write(class_report)

# Generate a confusion matrix

# Generate a confusion matrix

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_ovr).plot()



from sklearn.metrics import confusion_matrix

# First, compute the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred_ovr)

# Then print it
print("Confusion Matrix:")
print(conf_matrix)

# Then display it visually
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_ovr)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()



# Save the trained model to a .sav file
joblib.dump(knn_classifier_ovr, 'knn_model_ovr.sav')
