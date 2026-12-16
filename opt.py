import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.model_selection import GridSearchCV

df_morgan = pd.read_csv("./data/morgan.csv", index_col=0)
Y = df_morgan['Y']
df_morgan.drop(columns=["Y"], inplace=True)
x_opt_train, x_opt_test, y_opt_train, y_opt_test = train_test_split(
    df_morgan, Y, stratify=Y)

searchspace = {
    'C': np.logspace(1e-6, 2, 10),
    'gamma': np.logspace(1e-6, 1e+1, 10),
    'degree': np.arange(1, 8),
    'kernel': ['linear', 'poly', 'rbf']
}
svc_grid = GridSearchCV(
    estimator=SVC(), param_grid=searchspace, cv=3, n_jobs=-1, verbose=2)
# svc_grid.fit(x_opt_train, y_opt_train)
# print(f"best params {svc_grid.best_params_}")
# print(f"best score {svc_grid.best_score_}")

pt = BayesSearchCV(
    SVC(),
    {
        'C': Real(1e-6, 1e+6, prior='log-uniform'),
        'gamma': Real(1e-6, 1e+1, prior='log-uniform'),
        'degree': Integer(1, 8),
        'kernel': Categorical(['linear', 'poly', 'rbf']),
    },
    n_iter=32,
    random_state=0,
    verbose=2,
    n_jobs=-1,
    n_points=4
)
opt = pt.fit(x_opt_train, y_opt_train)

print(f"best params {svc_grid.best_params_}")
print(f"best score {svc_grid.best_score_}")
