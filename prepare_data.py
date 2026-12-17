"""Convert 5-minute readings to the hourly data/history.csv that VoltIQ uses.
Usage: python prepare_data.py path/to/dataset_2.csv"""
import sys
from pathlib import Path
import pandas as pd

df = pd.read_csv(sys.argv[1], usecols=["datetime", "Power demand"], parse_dates=["datetime"])
s = df.drop_duplicates("datetime").set_index("datetime")["Power demand"].sort_index()
s = s[s > 0]
counts = s.resample("h").count()
hourly = s.resample("h").mean()
if counts.iloc[-1] < 12:  # drop an unfinished last hour
    hourly = hourly.iloc[:-1]
missing = int(hourly.isna().sum())
hourly = hourly.interpolate().round(2)
out = Path(__file__).resolve().parent / "data" / "history.csv"
hourly.rename("load_mw").rename_axis("timestamp").to_csv(out)
print(f"{len(hourly)} hourly rows, {missing} gaps filled, {hourly.index[0]} to {hourly.index[-1]}")
print(f"min {hourly.min()}  max {hourly.max()}")
