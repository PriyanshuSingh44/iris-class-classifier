import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.svm import SVC
import pickle

# load the dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
names = ['sepal-lenght', 'sepal-width', 'petal-length', 'petal-width', 'class']
dataset = pd.read_csv(url, names=names)

#Split-out validation dataset
x = dataset.drop('class', axis=1)
y = dataset['class']
x_train, x_val, y_train, y_val = train_test_split(x,y, random_state=1)

# Make predictions on validation datsset
model = SVC(gamma='auto')
model.fit(x_train, y_train)

# ---- Save the model to a pickle file ----
filename = 'svc_model.pkl'
with open(filename, 'wb') as file:
    pickle.dump(model, file)
print(f"Model saved to {filename}")
# ------------------------------------------

# Evalute predicitons
predictions = model.predict(x_val)
print("\n--- Original model preformance ---")
print(f"Accuracy: {accuracy_score(y_val, predictions)}")
print(f"Confusion Matrix:\n {confusion_matrix(y_val, predictions)}")
print(f"Classification Report:\n {classification_report(y_val, predictions)}")

# ---- Loading and using the saved model ----
with open(filename, 'rb') as file:
    loaded_model = pickle.load(file)

loaded_model_predictions = loaded_model.predict(x_val)
print("\n--- Loaded Model Performance ---")
print(f"Accuracy: {accuracy_score(y_val, loaded_model_predictions)}")