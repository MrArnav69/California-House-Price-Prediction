import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix


def plot_histograms(housing):
    housing.hist(bins=50, figsize=(12, 8))
    plt.show()


def plot_income_categories(cat_counts):
    cat_counts.plot.bar(rot=0, grid=True)
    plt.xlabel("Income category")
    plt.ylabel("Number of districts")
    plt.show()


def plot_geography(housing, alpha=0.2):
    housing.plot(kind="scatter", x="longitude", y="latitude",
                 grid=True, alpha=alpha)
    plt.show()


def plot_housing_prices(housing, figsize=(10, 7)):
    housing.plot(kind="scatter", x="longitude", y="latitude", grid=True,
                 s=housing["population"] / 100, label="population",
                 c="median_house_value", cmap="jet", colorbar=True,
                 legend=True, sharex=False, figsize=figsize)
    plt.show()


def plot_scatter_matrix(housing, attributes):
    scatter_matrix(housing[attributes], figsize=(12, 8))
    plt.show()


def plot_income_vs_price(housing):
    housing.plot(kind="scatter", x="median_income",
                 y="median_house_value", alpha=0.1, grid=True)
    plt.show()
