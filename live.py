"""Live mode: 5-minute Delhi load from the SLDC website, 24-hour forecast from the latest reading."""
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import model

URL = "https://www.delhisldc.org/Loaddata.aspx?mode={:%d/%m/%Y}"
CACHE = model.DATA_FILE.parent / "live_5min.csv"
IST = timezone(timedelta(hours=5, minutes=30))
_model = None

class Rows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], None
    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = ""
    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.rows:
            self.rows[-1].append(self.cell.strip())
            self.cell = None

def fetch_html(day):
    request = urllib.request.Request(URL.format(day), headers={"User-Agent": "Mozilla/5.0 VoltIQ student project"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")

def parse_day(html, day):
    parser = Rows()
    parser.feed(html)
    column, readings = None, {}
    for row in parser.rows:
        upper = [c.upper() for c in row]
        if "DELHI" in upper:
            column = upper.index("DELHI")
        elif column is not None and len(row) > column and re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", row[0]):
            try:
                value = float(row[column])
            except ValueError:
                continue
            hour, minute = map(int, row[0].split(":")[:2])
            if value > 0 and hour < 24:
                readings[datetime(day.year, day.month, day.day, hour, minute)] = value
    return readings

def live_series():
    now = datetime.now(IST).replace(tzinfo=None)
    saved = pd.Series(dtype=float)
    if CACHE.exists():
        saved = pd.read_csv(CACHE, index_col=0, parse_dates=True).iloc[:, 0]
    days = [(now - timedelta(days=n)).date() for n in range(9, -1, -1)]
    have = saved.groupby(saved.index.date).size().to_dict() if len(saved) else {}
    # Past days are downloaded once. Today and yesterday are always refreshed.
    for day in days:
        if day >= days[-2] or have.get(day, 0) < 280:
            new = parse_day(fetch_html(day), day)
            if new:
                saved = pd.concat([saved, pd.Series(new)])
    if saved.empty:
        raise ValueError("No readings found on the SLDC page. It may be down or its layout may have changed.")
    saved = saved[~saved.index.duplicated(keep="last")].sort_index()
    saved = saved[saved.index >= pd.Timestamp(days[0])]
    saved.rename("load_mw").rename_axis("timestamp").to_csv(CACHE)
    return saved, now

def trained_model():
    global _model
    if _model is None:
        df = model.load_history()
        X, y = model.build_training_data(df["load_mw"].to_numpy(float), df["timestamp"].to_list())
        _model = (RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=2,
                                        random_state=42, n_jobs=-1).fit(X, y), len(df))
    return _model

def build_forecast():
    series, now = live_series()
    end = series.index[-1]
    # Hourly blocks that end at the newest reading, so each new reading updates the forecast.
    hourly = series.resample("60min", origin=end + pd.Timedelta(minutes=5)).mean()
    if len(hourly) < 169 or hourly.tail(168).isna().mean() > 0.2:
        raise ValueError("Not enough recent SLDC readings: about 7 days are needed.")
    hourly = hourly.interpolate().bfill()
    forest, rows = trained_model()
    history, forecast = list(hourly.to_numpy()), []
    for step in range(1, 25):
        t = hourly.index[-1] + pd.Timedelta(hours=step)
        p = float(forest.predict(np.asarray([model.make_features(history, t)]))[0])
        history.append(p)
        forecast.append({"hour": t.strftime("%Y-%m-%d %H:%M"), "label": t.strftime("%H:%M"), "load_mw": round(p, 2)})
    values = [f["load_mw"] for f in forecast]
    sections = [{"name": f"Hours {i + 1}-{i + 8}", "total_mwh": round(sum(values[i:i + 8]), 2),
                 "average_mw": round(sum(values[i:i + 8]) / 8, 2), "peak_mw": max(values[i:i + 8])} for i in (0, 8, 16)]
    stale = "WARNING, OLD DATA. " if now - end > timedelta(minutes=30) else ""
    return {
        "forecast": forecast, "sections": sections, "metrics": {},
        "summary": {"total_mwh": round(sum(values), 2), "total_gwh": round(sum(values) / 1000, 4),
                    "average_mw": round(sum(values) / 24, 2), "peak_mw": max(values), "minimum_mw": min(values)},
        "data_mode": f"{stale}LIVE DELHI SLDC. Actual load now: {series.iloc[-1]:.0f} MW at {end:%d %b %Y %H:%M}. "
                     f"PREDICTION STARTS: {forecast[0]['hour']}",
        "history_rows": rows, "last_observation": end.isoformat(),
    }
