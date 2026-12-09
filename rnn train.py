import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from imblearn.combine import SMOTETomek
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.utils import to_categorical

# Load the dataset
data = pd.read_csv('data.csv')

# Separate features and labels
X = data.drop('Attack Type', axis=1)
y = data['Attack Type']

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(include=['object']).columns
numerical_columns = X.select_dtypes(include=['float64']).columns

# Preprocess categorical columns (Label Encoding)
label_encoders = {}
for col in categorical_columns:
    label_encoders[col] = LabelEncoder()
    X[col] = label_encoders[col].fit_transform(X[col])

# Standardize numerical columns
scaler = StandardScaler()
X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

# Save the scaler model
joblib.dump(scaler, 'scaler_model_combined.sav')

# Apply SMOTE and Tomek Links for resampling
smt = SMOTETomek()
X_resampled, y_resampled = smt.fit_resample(X, y)

# Encode labels
label_encoder = LabelEncoder()
y_resampled_encoded = label_encoder.fit_transform(y_resampled)

# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled_encoded, test_size=0.2, random_state=42)

# Train KNN model with OneVsRestClassifier
knn_classifier_ovr = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=2))
knn_classifier_ovr.fit(X_train, y_train)

# Predict using KNN model
y_pred_knn = knn_classifier_ovr.predict(X_test)
accuracy_knn = accuracy_score(y_test, y_pred_knn)

# Save KNN model
joblib.dump(knn_classifier_ovr, 'knn_model_ovr.sav')

# Prepare data for RNN model
X_resampled_rnn = np.array(X_resampled).reshape((X_resampled.shape[0], 1, X_resampled.shape[1]))
y_resampled_rnn = to_categorical(y_resampled_encoded)

X_train_rnn, X_test_rnn, y_train_rnn, y_test_rnn = train_test_split(X_resampled_rnn, y_resampled_rnn, test_size=0.2, random_state=42)

# Build RNN model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(X_train_rnn.shape[1], X_train_rnn.shape[2])))
model.add(Dense(y_train_rnn.shape[1], activation='softmax'))

# Compile and train RNN
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train_rnn, y_train_rnn, epochs=3, batch_size=64, validation_data=(X_test_rnn, y_test_rnn), verbose=2)

# Evaluate RNN Model
loss_rnn, accuracy_rnn = model.evaluate(X_test_rnn, y_test_rnn)

# Save RNN model
model.save('rnn_model.h5')

# Predict using RNN model
y_pred_rnn = np.argmax(model.predict(X_test_rnn), axis=1)
y_test_classes_rnn = np.argmax(y_test_rnn, axis=1)

# Combine predictions using majority voting
y_pred_combined = (y_pred_knn + y_pred_rnn) // 2  # Majority voting

# Compute and plot the combined confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_combined).plot()
from sklearn.metrics import confusion_matrix



# Then display it visually
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_combined)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()


# Print accuracy scores
print(f"KNN Accuracy: {accuracy_knn}")
print(f"RNN Accuracy: {accuracy_rnn}")
print(f"Total Accuracy: {(accuracy_knn + accuracy_rnn) / 2}")

# Print classification report
class_report = classification_report(y_test, y_pred_combined)
print("Classification Report:\n", class_report)

# Save combined models
combined_model = {'knn_model': knn_classifier_ovr, 'rnn_model': model}
joblib.dump(combined_model, 'combined_knn_rnn_model.sav')
