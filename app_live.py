import app
import live

app.build_forecast = live.build_forecast
print("LIVE mode: http://127.0.0.1:8000")
app.app.run(host="127.0.0.1", port=8000, debug=False)
