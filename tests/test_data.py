from io import BytesIO
from unittest.mock import MagicMock
import pandas as pd
from train import load_data


#проверяем чтение небольшого файла без подключения к s3
def test_load_data(monkeypatch):
#задаем настройки для теста
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")


    #создаем содержимое небольшого csv для теста. В файле будет 2 строки с ценой и количеством спален
    csv_data = b"price,bedrooms\n100,1\n200,2\n"
    #создаем объект, который будет заменять настоящий s3
    s3_mock = MagicMock()
    #задаем ответ клиента при вызове get_object.BytesIO позволяет прочитать нам csv_data как файл
    s3_mock.get_object.return_value = {"Body": BytesIO(csv_data)}
    #подменяем создание настоящего s3 клиента нашим тестовым объектом
    monkeypatch.setattr("train.boto3.client", lambda *args, **kwargs: s3_mock)
    #вызываем функцию загрузки данных из train.py
    result = load_data()
    #создаем таблицу, которую хотим получить после чтения csv
    expected = pd.DataFrame({"price": [100, 200],"bedrooms": [1, 2]})
    #проверяем, что полученная таблица совпадает с ожидаемой
    pd.testing.assert_frame_equal(result, expected)
    #проверяем, что функция запросила нужный файл из нужного бакета
    s3_mock.get_object.assert_called_once_with(Bucket="test-bucket",Key="test.csv")







#создаем небольшой csv вместо файла из s3
    csv_data = b"price,bedrooms\n100,1\n200,2\n"
    s3_mock = MagicMock()
    s3_mock.get_object.return_value = {"Body": BytesIO(csv_data)}

    #подменяем создание s3-клиента
    monkeypatch.setattr("train.boto3.client", lambda *args, **kwargs: s3_mock)

    #вызываем функцию и проверяем результат
    result = load_data()
    expected = pd.DataFrame({
        "price": [100, 200],
        "bedrooms": [1, 2]
    })

    pd.testing.assert_frame_equal(result, expected)
    s3_mock.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )