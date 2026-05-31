from pathlib import Path
import pandas as pd
import tarfile
import urllib.request


data_path = Path(__file__).resolve().parents[2] / "data" / "raw"
tgz_path = data_path / "housing.tgz"
csv_path = data_path / "housing.csv"


def load_housing_data():
    if not tgz_path.is_file():
        data_path.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tgz_path)
        with tarfile.open(tgz_path) as housing_tarball:
            housing_tarball.extractall(path=data_path, filter="data")
    return pd.read_csv(csv_path)
