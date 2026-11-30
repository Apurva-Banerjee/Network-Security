import os
import sys
import glob
import certifi
import pymongo
import pandas as pd
from dotenv import load_dotenv

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import RedirectResponse
from uvicorn import run as app_run

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.utils.ml_utils.model.estimator import NetworkModel
from networksecurity.pipeline.training_pipeline import TrainingPipeline
from networksecurity.utils.main_utils.utils import load_object
from networksecurity.constants.training_pipeline import (
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DATABASE_NAME,
    TARGET_COLUMN,
)

load_dotenv()
ca = certifi.where()
mongo_db_url = os.getenv("MONGO_DB_URL")

client = pymongo.MongoClient(mongo_db_url, tlsCAFile=ca)
database = client[DATA_INGESTION_DATABASE_NAME]
collection = database[DATA_INGESTION_COLLECTION_NAME]

app = FastAPI(
    title="Network Security API",
    description="Phishing Detection MLOps API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="./templates")


def get_inference_model() -> NetworkModel:
    """Loads final_model artifacts or falls back to the latest Artifacts run."""
    final_model_path = os.path.join("final_model", "model.pkl")
    final_preprocessor_path = os.path.join("final_model", "preprocessor.pkl")

    if os.path.exists(final_model_path):
        loaded_model = load_object(final_model_path)
        if isinstance(loaded_model, NetworkModel):
            return loaded_model
        if os.path.exists(final_preprocessor_path):
            preprocessor = load_object(final_preprocessor_path)
            return NetworkModel(preprocessor=preprocessor, model=loaded_model)

    # Fallback: pick the most recent model artifact from Artifacts/<timestamp>/...
    model_candidates = sorted(
        glob.glob(os.path.join("Artifacts", "*", "model_trainer", "trained_model", "*")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not model_candidates:
        raise FileNotFoundError(
            "No trained model found in 'final_model/' or 'Artifacts/'. Run GET /train first."
        )

    latest_model = load_object(model_candidates[0])
    if isinstance(latest_model, NetworkModel):
        return latest_model

    preprocessor_candidates = sorted(
        glob.glob(os.path.join("Artifacts", "*", "data_transformation", "transformed", "transformed_object*")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not preprocessor_candidates:
        raise FileNotFoundError("No preprocessor artifact found in 'Artifacts/'.")

    preprocessor = load_object(preprocessor_candidates[0])
    return NetworkModel(preprocessor=preprocessor, model=latest_model)


@app.get("/", tags=["authentication"])
async def index():
    return RedirectResponse(url="/docs")


@app.get("/train")
async def train_route():
    try:
        training_pipeline = TrainingPipeline()
        training_pipeline.run_pipeline()
        return Response(content="Training completed successfully.", status_code=200)
    except Exception as e:
        raise NetworkSecurityException(e, sys)


@app.post("/predict")
async def predict_route(request: Request, file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)

        # Drop target or accidental index columns if present in uploaded CSV
        cols_to_drop = [col for col in [TARGET_COLUMN, "Unnamed: 0"] if col in df.columns]
        df_features = df.drop(columns=cols_to_drop) if cols_to_drop else df.copy()

        # Perform any necessary data preprocessing
        network_model = get_inference_model()
        y_pred = network_model.predict(df_features)

        df["predicted_column"] = y_pred

        os.makedirs("prediction_output", exist_ok=True)
        df.to_csv("prediction_output/output.csv", index=False)

        table_html = df.to_html(classes="table table-striped", index=False)

        if os.path.exists(os.path.join("templates", "table.html")):
            return templates.TemplateResponse(
                request=request,
                name="table.html",
                context={"table_html": table_html, "table": table_html},
            )

        return HTMLResponse(content=table_html, status_code=200)

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    app_run(app, host="localhost", port=8000)