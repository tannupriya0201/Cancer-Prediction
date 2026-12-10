import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = load_breast_cancer()
cols = ["mean radius","mean texture", "mean perimeter", "mean area", "mean smoothness"]

X = pd.DataFrame(data.data, columns=data.feature_names)[cols]
Y = data.target

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)


print("Accuracy:", accuracy_score(Y_test, model.predict(X_test)))
joblib.dump(model,"model.pkl")