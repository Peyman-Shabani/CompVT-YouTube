import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

# ---- 569 real patients, 30 measurements each
data = load_breast_cancer()
X, y = data.data, data.target
print(X.shape)

models = {
    "one tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(300, random_state=0),
    "boosting": GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.1, subsample=0.5,
        max_features="sqrt", random_state=0)}

# ---- 10 parts, each one is the test once; repeated 3 times
folds = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=0)
for name, model in models.items():
    s = 100 * cross_val_score(model, X, y, cv=folds, n_jobs=4)
    print(f"{name:14s} {s.mean():.1f}% right, {100 - s.mean():.1f}% wrong")

# ---- which measurements does the forest use the most?
forest = models["random forest"].fit(X, y)
for i in np.argsort(-forest.feature_importances_)[:5]:
    print(f"{data.feature_names[i]:22s}",
          f"{100 * forest.feature_importances_[i]:.0f}%")
