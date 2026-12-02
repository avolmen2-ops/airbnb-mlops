import pickle
from pathlib import Path
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat


#путь к сохраненному пайплайну
MODEL_PATH = Path("model/model.pkl")

#описываем входные признаки. Проверка структуры и типов входных данных
class HousingFeatures(BaseModel):
#только конечные вещественные числа. широта от -90 до 90, долгота от -180 до 180
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
#вместимость строго больше 0
    accommodates: int = Field(gt=0)
#допускаем None и допускаем 0
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
#разрешаем None, минимум одну ночь
    minimum_nights: FiniteFloat | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

#описываем формат ответа
class PredictionOutput(BaseModel):
    predicted_price: float

#загружаем сохраненную модель при запуске api
@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    print("модель успешно загружена")
    yield

#создаем само приложение FastAPI
app = FastAPI(title="Airbnb Price Prediction API",lifespan=lifespan)
#проверяем, что api работает и модель загружена
@app.get("/health")
def health():
    return {"status": "ok","model_loaded": hasattr(app.state, "model")}

#получаем предсказание стоимости аренды
@app.post("/predict", response_model=PredictionOutput)
#FastAPI берет json из запроса и проверяет его по правилам HousingFeatures
def predict(features: HousingFeatures):
    df = pd.DataFrame([features.model_dump()])
#берем пайплайн, который загрузили, он сам обработает признаки и предскажет цену
    prediction = app.state.model.predict(df)[0]
    return {"predicted_price": float(prediction)}