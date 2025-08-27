import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.svm import SVC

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
predictions = model.predict(x_val)

# Evalute predicitons
print(accuracy_score(y_val, predictions))
print(confusion_matrix(y_val, predictions))
print(classification_report(y_val, predictions))