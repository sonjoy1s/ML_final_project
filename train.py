import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier, VotingClassifier, StackingClassifier
#from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# Load dataset
df = pd.read_csv("train.csv")


# target variable
X = df.drop('price_range',axis=1)
y = df['price_range']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

num_pipe = Pipeline(
    [
        ('imputer', SimpleImputer(strategy='median')),
        ('std_scaler', StandardScaler())
    ]
)



lrg_pipe = Pipeline(
    [
        ('preprocessor',num_pipe),
        ('model',LogisticRegression(max_iter=500))
    
    ]
)


param_grid = {'model__solver': ['lbfgs', 'saga'],
              'model__penalty': ['l2'],
              'model__C': [0.01,0.1,1,10,100],
              'model__max_iter': [1000,5000]
              }

from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import GridSearchCV
grid_search = GridSearchCV(
    estimator=lrg_pipe,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)

print("Best Parameters Found:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_)

best_lr_model = grid_search.best_estimator_

y_pred = best_lr_model.predict(X_test)
print("Final Test Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

filename = "mobile_price_lr_model.pkl"

with open(filename, "wb") as file:
    pickle.dump(best_lr_model, file)

print("Model saved successfully using pickle!")
