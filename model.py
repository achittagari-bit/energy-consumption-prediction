from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "history.csv"
STEP_SECONDS = 290  # demo mode adds one simulated hour about every 5 minutes

def demo_marker():
    return DATA_FILE.parent / "DEMO.txt"

def file_hash():
    return hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()

def advance_demo():
    """Append a simulated hour, only to an unedited demo file, never to real or edited data."""
    marker = demo_marker()
    if (DATA_FILE.parent / "REAL_DATA.txt").exists() or not marker.exists():
        return
    if marker.read_text() != file_hash() or time.time() - DATA_FILE.stat().st_mtime < STEP_SECONDS:
        return
    df = pd.read_csv(DATA_FILE)
    next_time = pd.Timestamp(df["timestamp"].iloc[-1]) + pd.Timedelta(hours=1)
    # Same hour last week, plus random variation.
    load = max(250.0, float(df["load_mw"].iloc[-168]) + float(np.random.normal(0, 22)))
    with DATA_FILE.open("a", newline="") as f:
        f.write(f"{next_time},{load:.2f}\n")
    marker.write_text(file_hash())

def create_demo_history():
    """Create clearly labelled synthetic hourly data for first-time demonstration."""
    rng = np.random.default_rng(42)
    periods = 24 * 120
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=periods, freq="h")
    hour = timestamps.hour.to_numpy()
    day = timestamps.dayofweek.to_numpy()
    daily = 900 + 170 * np.sin((hour - 8) * 2 * np.pi / 24) + 90 * np.sin((hour - 17) * 4 * np.pi / 24)
    weekly = np.where(day >= 5, -55, 35)
    trend = np.linspace(-25, 35, periods)
    noise = rng.normal(0, 22, periods)
    load = np.maximum(250, daily + weekly + trend + noise)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": timestamps, "load_mw": load.round(2)}).to_csv(DATA_FILE, index=False)
    demo_marker().write_text(file_hash())
    print("Created synthetic demo history at data/history.csv.")
    print("Replace it with genuine hourly measurements for real forecasts.")

def load_history():
    # A missing, blank or header-only file has no data, so demo data can safely be created.
    # A file with any data row is never overwritten.
    text = DATA_FILE.read_text(encoding="utf-8-sig", errors="replace") if DATA_FILE.exists() else ""
    lines = [line for line in text.splitlines() if line.strip(" ,;\t")]
    header_only = len(lines) == 1 and "timestamp" in lines[0] and "load_mw" in lines[0]
    if not lines or header_only:
        if (DATA_FILE.parent / "REAL_DATA.txt").exists():
            raise ValueError("history.csv has no data rows. Add your measurements, or delete data/REAL_DATA.txt to use demo data.")
        create_demo_history()

    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    required = {"timestamp", "load_mw"}
    if not required.issubset(df.columns):
        raise ValueError("history.csv must contain exactly these required columns: timestamp, load_mw")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["load_mw"] = pd.to_numeric(df["load_mw"], errors="coerce")
    df = df.dropna(subset=["timestamp", "load_mw"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    if len(df) < 200:
        raise ValueError(f"Need at least 200 valid hourly rows in data/history.csv; found {len(df)}.")
    return df

def make_features(series, timestamp):
    values = np.asarray(series, dtype=float)
    t = pd.Timestamp(timestamp)
    return [
        values[-1],
        values[-min(24, len(values))],
        values[-min(168, len(values))],
        float(np.mean(values[-min(24, len(values)):])),
        float(np.mean(values[-min(168, len(values)):])),
        np.sin(2 * np.pi * t.hour / 24),
        np.cos(2 * np.pi * t.hour / 24),
        np.sin(2 * np.pi * t.dayofweek / 7),
        np.cos(2 * np.pi * t.dayofweek / 7),
    ]

def build_training_data(values, timestamps):
    X, y = [], []
    for i in range(168, len(values)):
        X.append(make_features(values[:i], timestamps[i]))
        y.append(values[i])
    return np.asarray(X), np.asarray(y)

_cache = {}

def day_ahead_error(model, values, timestamps, start):
    """Test true 24-hour forecasts: one per day, fed by the model's own predictions."""
    origins = range(start, len(values) - 23, 24)
    histories = [list(values[i - 168:i]) for i in origins]
    predicted = []
    for step in range(24):
        p = model.predict(np.asarray([make_features(h, timestamps[i + step]) for h, i in zip(histories, origins)]))
        for h, v in zip(histories, p):
            h.append(v)
        predicted.append(p)
    actual = np.asarray([values[i:i + 24] for i in origins])
    errors = np.abs(np.asarray(predicted).T - actual)
    return round(float(errors.mean()), 2), round(float((errors / actual).mean() * 100), 2)

def build_forecast():
    """Retrain only when history.csv has changed."""
    load_history()
    advance_demo()
    key = DATA_FILE.stat().st_mtime_ns
    if _cache.get("key") != key:
        _cache.update(key=key, result=train_and_forecast())
    return dict(_cache["result"])

def train_and_forecast():
    df = load_history()
    values = df["load_mw"].to_numpy(dtype=float)
    timestamps = df["timestamp"].to_list()

    X, y = build_training_data(values, timestamps)
    if len(X) < 30:
        raise ValueError("Not enough training rows after preparing lag features.")

    split = max(int(len(X) * 0.8), 1)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    metrics = {}
    if len(X_test):
        predicted = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))
        metrics = {
            "mae_mw": round(float(mean_absolute_error(y_test, predicted)), 2),
            "rmse_mw": round(rmse, 2),
            "r2": round(float(r2_score(y_test, predicted)), 4)
        }
        metrics["day_ahead_mae_mw"], metrics["day_ahead_mape_pct"] = day_ahead_error(model, values, timestamps, split + 168)
        print(f"Trained on {len(X_train)} hours, tested on {len(X_test)} hours from {timestamps[split + 168]}")
        print("Test results:", metrics)

    # Refit on all available historical rows before making the future forecast.
    model.fit(X, y)

    history = list(values)
    last_time = pd.Timestamp(timestamps[-1])
    forecast = []
    for step in range(1, 25):
        future_time = last_time + pd.Timedelta(hours=step)
        features = np.asarray([make_features(history, future_time)])
        prediction = max(0.0, float(model.predict(features)[0]))
        forecast.append({
            "hour": future_time.strftime("%Y-%m-%d %H:%M"),
            "label": future_time.strftime("%H:%M"),
            "load_mw": round(prediction, 2)
        })
        history.append(prediction)

    # Hourly average MW sustained for one hour corresponds numerically to MWh.
    total_mwh = sum(item["load_mw"] for item in forecast)
    sections = []
    for section_index in range(3):
        chunk = forecast[section_index * 8:(section_index + 1) * 8]
        sections.append({
            "name": f"Hours {section_index * 8 + 1}-{(section_index + 1) * 8}",
            "start_hour": section_index * 8 + 1,
            "end_hour": (section_index + 1) * 8,
            "total_mwh": round(sum(item["load_mw"] for item in chunk), 2),
            "average_mw": round(float(np.mean([item["load_mw"] for item in chunk])), 2),
            "peak_mw": round(max(item["load_mw"] for item in chunk), 2)
        })

    forecast_values = [item["load_mw"] for item in forecast]
    real_data_file = DATA_FILE.parent / "REAL_DATA.txt"
    is_demo = demo_marker().exists() and demo_marker().read_text() == file_hash()
    data_mode = "REAL HISTORICAL DATA" if real_data_file.exists() else "DEMO / SYNTHETIC DATA" if is_demo else "UPLOADED DATASET"
    stamp = "%d %b %Y %H:%M"
    data_mode += f". PREDICTION STARTS: {pd.Timestamp(forecast[0]['hour']).strftime(stamp)}, ends: {(pd.Timestamp(forecast[-1]['hour']) + pd.Timedelta(hours=1)).strftime(stamp)}"

    return {
        "forecast": forecast,
        "sections": sections,
        "summary": {
            "total_mwh": round(total_mwh, 2),
            "total_gwh": round(total_mwh / 1000, 4),
            "average_mw": round(float(np.mean(forecast_values)), 2),
            "peak_mw": round(max(forecast_values), 2),
            "minimum_mw": round(min(forecast_values), 2)
        },
        "metrics": metrics,
        "data_mode": data_mode,
        "history_rows": int(len(df)),
        "last_observation": pd.Timestamp(timestamps[-1]).isoformat()
    }
