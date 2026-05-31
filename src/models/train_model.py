import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from scipy.stats import randint

from src.features.build_features import build_preprocessing_pipeline


def train_linear_regression(housing, housing_labels):
    preprocessing = build_preprocessing_pipeline()
    lin_reg = make_pipeline(preprocessing, LinearRegression())
    lin_reg.fit(housing, housing_labels)
    predictions = lin_reg.predict(housing)
    rmse = root_mean_squared_error(housing_labels, predictions)
    return lin_reg, rmse


def train_decision_tree(housing, housing_labels, random_state=42):
    preprocessing = build_preprocessing_pipeline()
    tree_reg = make_pipeline(preprocessing,
                             DecisionTreeRegressor(random_state=random_state))
    tree_reg.fit(housing, housing_labels)
    predictions = tree_reg.predict(housing)
    rmse = root_mean_squared_error(housing_labels, predictions)
    return tree_reg, rmse


def cross_val_decision_tree(housing, housing_labels, cv=10, random_state=42):
    preprocessing = build_preprocessing_pipeline()
    tree_reg = make_pipeline(preprocessing,
                             DecisionTreeRegressor(random_state=random_state))
    rmses = -cross_val_score(tree_reg, housing, housing_labels,
                             scoring="neg_root_mean_squared_error", cv=cv)
    return rmses


def cross_val_random_forest(housing, housing_labels, cv=10, random_state=42):
    preprocessing = build_preprocessing_pipeline()
    forest_reg = make_pipeline(preprocessing,
                               RandomForestRegressor(random_state=random_state))
    rmses = -cross_val_score(forest_reg, housing, housing_labels,
                             scoring="neg_root_mean_squared_error", cv=cv)
    return rmses


def grid_search_rf(housing, housing_labels, cv=3, random_state=42):
    preprocessing = build_preprocessing_pipeline()
    full_pipeline = make_pipeline(preprocessing,
                                  RandomForestRegressor(random_state=random_state))
    param_grid = [
        {'preprocessing__geo__n_clusters': [5, 8, 10],
         'randomforestregressor__max_features': [4, 6, 8]},
        {'preprocessing__geo__n_clusters': [10, 15],
         'randomforestregressor__max_features': [6, 8, 10]},
    ]
    grid_search = GridSearchCV(full_pipeline, param_grid, cv=cv,
                               scoring='neg_root_mean_squared_error')
    grid_search.fit(housing, housing_labels)
    return grid_search


def random_search_rf(housing, housing_labels, n_iter=10, cv=3, random_state=42):
    preprocessing = build_preprocessing_pipeline()
    full_pipeline = make_pipeline(preprocessing,
                                  RandomForestRegressor(random_state=random_state))
    param_distribs = {
        'preprocessing__geo__n_clusters': randint(low=3, high=50),
        'randomforestregressor__max_features': randint(low=2, high=20),
    }
    rnd_search = RandomizedSearchCV(
        full_pipeline, param_distributions=param_distribs,
        n_iter=n_iter, cv=cv,
        scoring='neg_root_mean_squared_error', random_state=random_state,
    )
    rnd_search.fit(housing, housing_labels)
    return rnd_search


def evaluate_on_test(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, predictions)
    return rmse, predictions
