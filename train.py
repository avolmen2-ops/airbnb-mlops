import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import boto3
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


#загружаем данные из S3
def load_data():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"]
    )

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"]
    )

    return pd.read_csv(response["Body"])


#создаем пайплайн
def build_pipeline():
    num_features = ["latitude","longitude","accommodates","bathrooms",
                    "bedrooms","beds","minimum_nights"]

    cat_features = ["neighbourhood_cleansed","property_type","room_type"]

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_features),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",sparse_output=False), cat_features)])

    model = TransformedTargetRegressor(regressor=RandomForestRegressor(
            n_estimators=100,random_state=42,n_jobs=-1),func=np.log1p,
        inverse_func=np.expm1)

    pipeline = Pipeline([("preprocessor", preprocessor),("model", model)])
    return pipeline


#основной процесс обучения
def main():
    df = load_data()
    print("Размер датасета:", df.shape)
    X = df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,
    random_state=42)
    pipeline = build_pipeline()
    print("Обучение модели")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print("MAE:", round(mean_absolute_error(y_test, y_pred), 3))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))
    print("R2:", round(r2_score(y_test, y_pred), 3))

    #сохраняем обученный пайплайн
    model_dir = Path("model")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir/"model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    print("Модель сохранена:", model_path)

#запуск функции main()
if __name__ == "__main__":
    main()