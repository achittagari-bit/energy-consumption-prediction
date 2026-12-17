# VoltIQ — 24-Hour Energy Forecast (VS Code)

## 1. Open the folder
Extract `VoltIQ.zip` and open the `VoltIQ` folder in VS Code.

## 2. Open the VS Code terminal
Use **Terminal → New Terminal**. Make sure the terminal is in the project folder.

## 3. Install dependencies
```powershell
python -m pip install -r requirements.txt
```

If `python` is not recognized, use the full path to your installed Python executable.

## 4. Start VoltIQ
```powershell
python app.py
```

Open this address in Chrome:
http://127.0.0.1:8000

Keep the terminal open while using the dashboard. Press `Ctrl+C` to stop the server.

## Automatic refresh
The dashboard requests a new forecast from `/api/forecast` every **5 minutes**. It updates the graph, hourly table, three 8-hour blocks, and 24-hour energy totals without reloading the page. A countdown is shown at the bottom.

The server reloads `data/history.csv` and trains the forecasting model whenever a forecast is requested. Therefore, new genuine rows in the CSV can affect the next forecast. If the input history has not changed, the forecast may not change.

## Demo mode
With unedited demo data, one simulated hour is added about every 5 minutes, so the forecast visibly moves. Its timestamps run ahead of the real clock. Real or edited data is never appended to.

## Historical data format
Replace `data/history.csv` with your genuine hourly measurements. Required columns:

```csv
timestamp,load_mw
2026-01-01 00:00:00,842.5
2026-01-01 01:00:00,810.2
```

- `timestamp`: date and time of each hourly observation.
- `load_mw`: measured electricity demand in megawatts.
- At least 200 valid hourly records are required; 1000+ is recommended.
- Keep observations in chronological order (the application sorts them).
- Do not use synthetic/sample values as real measurements.

On first run, if the CSV contains only its header, the application creates synthetic demo data so the dashboard can run immediately. The dashboard clearly labels this as `DEMO / SYNTHETIC DATA`.

To mark your data as real after replacing the CSV with genuine measurements, create an empty file named `REAL_DATA.txt` inside the `data` folder. Only do this if the data is genuinely measured.

## Units
The model forecasts hourly average demand in MW. For each one-hour interval, the numerical MW value corresponds to MWh for that interval. The 24 hourly energy values are summed to produce total MWh; GWh = MWh / 1000.

## Important
This is a demonstration forecasting application, not a verified grid operator feed. The accuracy depends on the quality and coverage of the historical data. The demo data is synthetic and must not be represented as actual live electricity demand.

## Included dataset
`data/history.csv` holds hourly averages made from `dataset_2.csv`. To rebuild it: `python prepare_data.py path/to/dataset_2.csv`. Training and test results print in the terminal.

## Live mode
Run `python app_live.py` to forecast from the Delhi SLDC five-minute load table (internet needed).
