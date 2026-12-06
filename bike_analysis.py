"""Bike-Sharing Demand: Hourly Forecasting. Based on Project_A.pdf."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 4)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 100)

# Step 1: Load the data. Keep hour.csv in this same folder.
df = pd.read_csv("hour.csv")
print("Shape:", df.shape)
print(df.head())
df.info()
print(df.describe().round(2))

# Step 2: Data quality checks
print("Missing cells:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("cnt == casual + registered everywhere:",
      (df["cnt"] == df["casual"] + df["registered"]).all())
print("cnt min / max:", df["cnt"].min(), "/", df["cnt"].max())

# Step 3: Make the data readable
bikes = df.copy()
bikes["date"] = pd.to_datetime(bikes["dteday"])
bikes["datetime"] = bikes["date"] + pd.to_timedelta(bikes["hr"], unit="h")
bikes["year"] = bikes["yr"].map({0: 2011, 1: 2012})
bikes["season_name"] = bikes["season"].map({1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"})
bikes["weather"] = bikes["weathersit"].map({
    1: "Clear", 2: "Mist / cloudy", 3: "Light rain / snow", 4: "Heavy rain / storm"
})
bikes["day_name"] = bikes["date"].dt.day_name()
bikes["day_type"] = np.where(bikes["workingday"] == 1, "Working day", "Weekend / holiday")
bikes["temp_c"] = bikes["temp"] * 47 - 8
bikes["feels_like_c"] = bikes["atemp"] * 66 - 16
bikes["humidity_pct"] = bikes["hum"] * 100
bikes["wind_speed"] = bikes["windspeed"] * 67
print(bikes[["datetime", "season_name", "weather", "temp_c", "humidity_pct", "cnt"]].head())

# Step 4: Check missing hours
all_hours = pd.date_range(bikes["datetime"].min(), bikes["datetime"].max(), freq="h")
missing = all_hours.difference(bikes["datetime"])
print(f"Hours in data: {len(bikes):,}; expected: {len(all_hours):,}; missing: {len(missing):,}")
print(pd.Series(missing.date).value_counts().head(10))

# Step 5: Save cleaned data
bikes.to_csv("bikes_clean.csv", index=False)

# Headline KPIs
daily = bikes.groupby("date").agg(rides=("cnt", "sum"), casual=("casual", "sum"),
                                    registered=("registered", "sum"))
total_rides = bikes["cnt"].sum()
by_year = bikes.groupby("year")["cnt"].sum()
print(f"Total rides (2 years): {total_rides:,}")
print(f"Average rides per day: {daily['rides'].mean():,.0f}")
print(f"Casual riders' share: {bikes['casual'].sum() / total_rides:.1%}")
print(f"Growth 2011 -> 2012: {by_year[2012] / by_year[2011] - 1:+.1%}")
print(f"Busiest hour on average: {bikes.groupby('hr')['cnt'].mean().idxmax()}:00")
print("Busiest day:", daily["rides"].idxmax().date(), f"({daily['rides'].max():,} rides)")
print("Quietest day:", daily["rides"].idxmin().date(), f"({daily['rides'].min():,} rides)")

# Hour patterns: working days vs weekends/holidays
sns.lineplot(data=bikes, x="hr", y="cnt", hue="day_type", errorbar=None, marker="o")
plt.title("Average rides per hour: working days vs weekends/holidays")
plt.xlabel("Hour of day"); plt.ylabel("Average rides"); plt.xticks(range(0, 24, 2)); plt.tight_layout(); plt.show()

# Casual vs registered riders
users = (bikes.groupby(["day_type", "hr"])[["casual", "registered"]].mean().reset_index()
         .melt(id_vars=["day_type", "hr"], var_name="rider_type", value_name="avg_rides"))
g = sns.relplot(data=users, x="hr", y="avg_rides", hue="rider_type", col="day_type",
                kind="line", marker="o", height=4, aspect=1.3)
g.fig.suptitle("Who rides when? Casual vs registered riders", y=1.03); plt.show()

# Seasons and growth
monthly = bikes.groupby(["year", "mnth"])["cnt"].sum().reset_index()
sns.barplot(data=monthly, x="mnth", y="cnt", hue="year")
plt.title("Total rides per month, 2011 vs 2012"); plt.xlabel("Month"); plt.ylabel("Rides"); plt.tight_layout(); plt.show()
m = monthly.pivot(index="mnth", columns="year", values="cnt")
print("Every month higher in 2012?", (m[2012] > m[2011]).all())
print((m[2012] / m[2011] - 1).round(2).to_string())

# Weather
w = bikes.groupby("weather").agg(hours=("cnt", "size"), avg_rides=("cnt", "mean"))
print(w.sort_values("avg_rides", ascending=False).round(0))
weather_order = ["Clear", "Mist / cloudy", "Light rain / snow", "Heavy rain / storm"]
sns.barplot(data=bikes, x="weather", y="cnt", order=weather_order, errorbar=None, color="teal")
plt.title("Average rides per hour by weather"); plt.ylabel("Average rides"); plt.tight_layout(); plt.show()
print(f"Light rain vs clear: {w.loc['Light rain / snow', 'avg_rides'] / w.loc['Clear', 'avg_rides'] - 1:.1%}")

# Temperature in 2-degree bands
bikes["temp_band"] = (bikes["temp_c"] // 2) * 2
sns.lineplot(data=bikes, x="temp_band", y="cnt", errorbar=None, marker="o")
plt.title("Average rides per hour by temperature"); plt.xlabel("Temperature (C, 2-degree bands)"); plt.ylabel("Average rides"); plt.tight_layout(); plt.show()

# Weekday/hour heatmap and correlations
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
pivot = bikes.pivot_table(index="day_name", columns="hr", values="cnt", aggfunc="mean").loc[day_order]
plt.figure(figsize=(14, 4)); sns.heatmap(pivot, cmap="YlGnBu")
plt.title("Average rides by weekday and hour"); plt.xlabel("Hour"); plt.ylabel(""); plt.tight_layout(); plt.show()
cols = ["cnt", "temp_c", "feels_like_c", "humidity_pct", "wind_speed", "hr"]
plt.figure(figsize=(6.5, 5)); sns.heatmap(bikes[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Correlation between numeric columns"); plt.tight_layout(); plt.show()

# Statistical comparison: working days vs non-working days
from scipy.stats import mannwhitneyu
day_level = bikes.groupby(["date", "day_type"])["cnt"].sum().reset_index()
work = day_level.loc[day_level["day_type"] == "Working day", "cnt"]
off = day_level.loc[day_level["day_type"] == "Weekend / holiday", "cnt"]
print(f"Median rides per day working: {work.median():,.0f}; weekend/holiday: {off.median():,.0f}")
stat, p = mannwhitneyu(work, off)
print(f"p-value = {p:.4f}")

# Modelling: time-based split; casual and registered are not predictors
features = ["hr", "workingday", "holiday", "weekday", "mnth", "season", "yr",
            "weathersit", "temp_c", "feels_like_c", "humidity_pct", "wind_speed"]
target = "cnt"
cutoff = pd.Timestamp("2012-09-01")
train = bikes[bikes["date"] < cutoff]
test = bikes[bikes["date"] >= cutoff]
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
print(f"Train: {len(train):,} hours ({train['date'].min().date()} to {train['date'].max().date()})")
print(f"Test: {len(test):,} hours ({test['date'].min().date()} to {test['date'].max().date()})")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
results = {}
def evaluate(name, y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    results[name] = {"MAE": mean_absolute_error(y_true, y_pred),
                     "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
                     "R2": r2_score(y_true, y_pred)}
    print(f"{name:20s} MAE {results[name]['MAE']:6.1f}  RMSE {results[name]['RMSE']:6.1f}  R2 {results[name]['R2']:.2f}")
    return y_pred

# Baseline model
usual = train.groupby(["hr", "workingday"])["cnt"].mean().rename("baseline_pred")
base_pred = test.join(usual, on=["hr", "workingday"])["baseline_pred"]
base_pred = evaluate("Baseline (averages)", y_test, base_pred)

# Linear regression
from sklearn.linear_model import LinearRegression
cat_cols = ["hr", "weathersit", "season", "weekday", "mnth"]
X_all = pd.get_dummies(bikes[features], columns=cat_cols, drop_first=True, dtype=int)
Xl_train, Xl_test = X_all.loc[train.index], X_all.loc[test.index]
lin = LinearRegression().fit(Xl_train, y_train)
lin_pred = evaluate("Linear regression", y_test, lin.predict(Xl_test))

# Random forest
from sklearn.ensemble import RandomForestRegressor
import joblib
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = evaluate("Random forest", y_test, rf.predict(X_test))
print(pd.DataFrame(results).T.round(2))

# One test week: actual vs predicted
week = test["datetime"].between("2012-10-01", "2012-10-08")
plt.figure(figsize=(14, 4))
plt.plot(test.loc[week, "datetime"], y_test[week], label="Actual", lw=2)
plt.plot(test.loc[week, "datetime"], rf_pred[week.values], label="Random forest", ls="--")
plt.plot(test.loc[week, "datetime"], base_pred[week.values], label="Baseline", alpha=0.6)
plt.title("One test week: actual vs predicted rides per hour"); plt.legend(); plt.tight_layout(); plt.show()

# Feature importance
imp = pd.Series(rf.feature_importances_, index=features).sort_values()
imp.plot.barh(figsize=(8, 5), title="What drives demand? (random forest importance)")
plt.tight_layout(); plt.show()
print(imp.sort_values(ascending=False).round(3).to_string())

# Error analysis
check = test.assign(pred=rf_pred, abs_error=np.abs(y_test - rf_pred))
print(check.groupby("weather")["abs_error"].agg(["count", "mean"]).round(1))
print(check.groupby("day_type")["abs_error"].agg(["count", "mean"]).round(1))
print(check.sort_values("abs_error", ascending=False)[
    ["datetime", "day_name", "weather", "temp_c", "cnt", "pred"]
].head(10).round({"temp_c": 1, "pred": 0}))

# Save model and run sample what-if predictions
joblib.dump(rf, "bike_model.joblib")
def predict_rides(hour, working_day, weather, temp_c, humidity=60, wind=10,
                  month=6, season=3, weekday=3, holiday=0, year_code=1):
    row = pd.DataFrame([{
        "hr": hour, "workingday": working_day, "holiday": holiday, "weekday": weekday,
        "mnth": month, "season": season, "yr": year_code, "weathersit": weather,
        "temp_c": temp_c, "feels_like_c": temp_c, "humidity_pct": humidity,
        "wind_speed": wind,
    }])[features]
    return int(rf.predict(row)[0])

print("Weekday 8 am, clear, 22 C:    ", predict_rides(8, 1, 1, 22))
print("Weekday 8 am, light rain:     ", predict_rides(8, 1, 3, 22, humidity=90))
print("Sunday 2 pm, clear, 25 C:     ", predict_rides(14, 0, 1, 25, weekday=0))
