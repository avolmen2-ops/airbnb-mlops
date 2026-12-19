from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from api import app

#проверяем запрос на получение предсказания
def test_predict(monkeypatch):
#создаем модель-заглушку с заранее заданным ответом
    model_mock = MagicMock()
    model_mock.predict.return_value = [150.0]
#подставляем модель-заглушку вместо настоящей модели
    monkeypatch.setattr(app.state, "model", model_mock, raising=False)
#создаем тестовый клиент для обращения к api
    client = TestClient(app)
#задаем признаки жилья для запроса
    data = {"latitude": 51.5074,"longitude": -0.1278,
        "accommodates": 4,"bathrooms": 1,"bedrooms": 2,"beds": 2,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"}
#отправляем запрос к predict
    response = client.post("/predict", json=data)
#проверяем код ответа и полученную цену
    assert response.status_code == 200
    assert response.json()=={"predicted_price": 150.0}
#проверяем, что апи вызвал метод predict у модели
    model_mock.predict.assert_called_once()