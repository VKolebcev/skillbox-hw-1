import pandas
import datetime
import fastapi
import uvicorn
import pydantic
import catboost
import contextlib


BIG_CITIES = {
    "Yekaterinburg",
    "Krasnodar",
    "Kazan",
    "Samara",
    "Nizhny Novgorod",
    "Ufa",
    "Novosibirsk",
    "Krasnoyarsk",
    "Chelyabinsk",
    "Tula",
    "Voronezh",
    "Rostov-on-Don",
    "Irkutsk",
    "Grozny",
    "Balashikha",
    "Vladivostok",
    "Yaroslavl",
    "Sochi",
    "Tyumen",
    "Khimki",
    "Saratov",
    "Perm",
    "Vidnoye",
    "Odintsovo",
    "Mytishchi",
    "Izhevsk",
    "Zheleznodorozhny",
}

FEATURE_ORDER = [
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "device_category",
    "device_os",
    "device_brand",
    "device_browser",
    "geo_city_group",
    "screen_size_group",
    "screen_orientation",
    "part_of_day",
    "visit_number",
    "visit_hour",
    "weekday",
    "month",
    "is_russia",
]

MODEL_PATH = "models/catboost_model.cbm"

model = catboost.CatBoostClassifier()


class VisitData(pydantic.BaseModel):
    session_id: str
    client_id: str
    visit_date: str
    visit_time: str
    visit_number: int
    utm_source: str | None = None
    utm_medium: str | None = None
    utm_campaign: str | None = None
    utm_adcontent: str | None = None
    utm_keyword: str | None = None
    device_category: str | None = None
    device_os: str | None = None
    device_brand: str | None = None
    device_model: str | None = None
    device_screen_resolution: str | None = None
    device_browser: str | None = None
    geo_country: str | None = None
    geo_city: str | None = None


class PredictionResponse(pydantic.BaseModel):
    session_id: str
    prediction: int
    probability: float


def normalize_data(data: VisitData) -> pandas.DataFrame:
    def clean(val):
        if not val or str(val).lower() in ["(not set)", "not set", "none", "null", ""]:
            return None
        return str(val)

    # 1. Извлекаем "сырые" значения для обработки логики
    dev_cat = clean(data.device_category)
    dev_os = clean(data.device_os)
    dev_brand = clean(data.device_brand)
    dev_browser = clean(data.device_browser)
    geo_country = clean(data.geo_country)
    geo_city = clean(data.geo_city)

    # Маппинги ОС
    if dev_os == "Macintosh":
        dev_os = "macOS"
    if dev_os == "Windows Phone":
        dev_os = "Windows"

    if dev_cat == "mobile" and dev_os == "Linux":
        dev_os = "Android"

    # Восстановление OS
    if not dev_os:
        if dev_cat in ["mobile", "tablet"]:
            if dev_brand == "Apple":
                dev_os = "iOS"
            else:
                dev_os = "Android"
        elif dev_cat == "desktop":
            dev_os = "Other"

    # Восстановление Brand
    if not dev_brand:
        if dev_browser and "Samsung" in dev_browser:
            dev_brand = "Samsung"
        elif dev_os in ["iOS", "macOS"]:
            dev_brand = "Apple"
        elif dev_os in ["Windows", "Linux"]:
            brand_val = "Other"

    # Коррекция Apple (если есть ОС Apple, но бренд Other/None)
    if dev_os in ["iOS", "macOS"] and (not dev_brand or dev_brand == "Other"):
        dev_brand = "Apple"

    # 3. Сборка словаря с заполнением дефолтными значениями

    row = {
        "utm_source": clean(data.utm_source) or "direct",
        "utm_medium": clean(data.utm_medium) or "(none)",
        "utm_campaign": clean(data.utm_campaign) or "unknown_campaign",
        "utm_adcontent": clean(data.utm_adcontent) or "unknown_adcontent",
        "device_category": dev_cat or "mobile",
        "device_os": dev_os or "Other",
        "device_brand": dev_brand or "Other",
        "device_browser": clean(data.device_browser) or "Chrome",
        "visit_number": data.visit_number,
    }

    # 4. Feature Engineering: Гео
    if geo_country and geo_country.lower() == "russia":
        is_russia = 1
    else:
        is_russia = 0

    safe_city = geo_city if geo_city else "Unknown_city"

    if safe_city == "Moscow":
        city_group = "Moscow"
    elif safe_city == "Saint Petersburg":
        city_group = "Saint_Petersburg"
    elif not is_russia:
        city_group = "Foreign_city"
    elif safe_city in BIG_CITIES:
        city_group = "Big_Russian_city"
    else:
        city_group = "Small_Russian_city"

    row["geo_city_group"] = city_group
    row["is_russia"] = is_russia

    # 5. Feature Engineering: Дата и Время
    try:
        dt_date = datetime.datetime.strptime(data.visit_date, "%Y-%m-%d")
        row["weekday"] = dt_date.weekday()
        row["month"] = dt_date.month

        # Учитываем возможное наличие миллисекунд
        time_str = data.visit_time.split(".")[0]
        dt_time = datetime.datetime.strptime(time_str, "%H:%M:%S")
        hour = dt_time.hour
        row["visit_hour"] = hour

        if 7 <= hour <= 11:
            row["part_of_day"] = "morning"
        elif 12 <= hour <= 17:
            row["part_of_day"] = "day"
        elif 18 <= hour <= 21:
            row["part_of_day"] = "evening"
        else:
            row["part_of_day"] = "night"
    except (ValueError, TypeError):
        row["weekday"] = 0
        row["month"] = 1
        row["visit_hour"] = 12
        row["part_of_day"] = "day"

    # 6. Feature Engineering: Экран
    screen_w, screen_h = 0, 0
    try:
        res = clean(data.device_screen_resolution)
        if res:
            parts = res.lower().split("x")
            if len(parts) == 2:
                screen_w = int(parts[0])
                screen_h = int(parts[1])
    except:
        pass

    row["screen_orientation"] = "portrait" if screen_h >= screen_w else "landscape"

    area = screen_w * screen_h
    if area < 400_000:
        row["screen_size_group"] = "small"
    elif area < 900_000:
        row["screen_size_group"] = "medium"
    else:
        row["screen_size_group"] = "large"

    # Сборка DataFrame
    df = pandas.DataFrame([row])

    # Приведение типов
    df["visit_number"] = df["visit_number"].astype(int)
    df["visit_hour"] = df["visit_hour"].astype(int)
    df["weekday"] = df["weekday"].astype(int)
    df["month"] = df["month"].astype(int)
    df["is_russia"] = df["is_russia"].astype(int)

    return df[FEATURE_ORDER]


@contextlib.asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    try:
        model.load_model(MODEL_PATH)
        print(f"INFO: Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"CRITICAL WARNING: Failed to load model from {MODEL_PATH}. Error: {e}")
        print("Ensure the 'models' directory exists and contains 'catboost_model.cbm'.")

    yield

    print("INFO: Service shutting down.")


app = fastapi.FastAPI(title="SberAuto Prediction Service", lifespan=lifespan)


@app.get("/health")
def health_check():
    status = "ok" if model.is_fitted() else "model_not_loaded"
    return {"status": status}


@app.post("/predict", response_model=PredictionResponse)
def predict(visit: VisitData):
    if not model.is_fitted():
        raise fastapi.HTTPException(status_code=503, detail="Model is not loaded")
    try:
        features_df = normalize_data(visit)

        prediction = model.predict(features_df)[0]
        probability = model.predict_proba(features_df)[0][1]

        return PredictionResponse(
            session_id=visit.session_id, prediction=int(prediction), probability=float(probability)
        )
    except Exception as e:
        raise fastapi.HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
