import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit


def create_income_categories(housing: pd.DataFrame) -> pd.DataFrame:
    housing = housing.copy()
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    return housing


def stratified_train_test_split(housing: pd.DataFrame, test_size=0.2, random_state=42):
    housing_with_cat = create_income_categories(housing)
    strat_train_set, strat_test_set = train_test_split(
        housing_with_cat,
        test_size=test_size,
        stratify=housing_with_cat["income_cat"],
        random_state=random_state,
    )
    for set_ in (strat_train_set, strat_test_set):
        set_.drop("income_cat", axis=1, inplace=True)
    return strat_train_set, strat_test_set
