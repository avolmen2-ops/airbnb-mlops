import pandas as pd
from train import build_pipeline
import pickle


#проверяем преобразование данных и предсказания пайплайна
def test_pipeline_predictions(tmp_path):
#создаем небольшой набор данных с признаками жилья
    X = pd.DataFrame({"latitude": [51.50, 51.51, 51.52],"longitude": [-0.12, -0.13, -0.14],
        "accommodates": [2, 4, 3],"bathrooms": [1, None, 1],"bedrooms": [1, 2, 1],"beds": [1, 2, 2],
        "minimum_nights": [1, 2, 1],
        "neighbourhood_cleansed": ["Westminster", "Camden", "Camden"],
        "property_type": ["Apartment", "Apartment", "House"],
        "room_type": ["Entire home/apt", "Private room", "Entire home/apt"]})
#задаем цены для обучения
    y = [100, 200, 150]
#создаем пайплайн и уменьшаем число деревьев для быстрого теста
    pipeline = build_pipeline()
    pipeline.set_params(model__regressor__n_estimators=2)
#обучаем пайплайн на маленьком наборе
    pipeline.fit(X, y)
#проверяем, что преобразование признаков выполнилось для всех строк
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    assert transformed.shape[0] == len(X)
#проверяем, что модель вернула по одному предсказанию на объект
    predictions = pipeline.predict(X)
    assert len(predictions) == len(X)

#сохраняем обученный пайплайн во временный файл
    model_path = tmp_path/"pipeline.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
#загружаем пайплайн из файла
    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)



