import os
import sys

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging
from networksecurity.cloud.s3_syncer import S3Syncer
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.constants.training_pipeline import TRAINING_BUCKET_NAME

from networksecurity.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)

from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()
        self.s3_sync = S3Syncer()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            self.data_ingestion_config = DataIngestionConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info(f"Start data ingestion with config: {self.data_ingestion_config}")
            data_ingestion = DataIngestion(data_ingestion_config=self.data_ingestion_config)
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info(f"Data ingestion completed with artifact: {data_ingestion_artifact}")
            return data_ingestion_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            data_validation_config = DataValidationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            data_validation = DataValidation(
                data_validation_config=data_validation_config,
                data_ingestion_artifact=data_ingestion_artifact,
            )
            logging.info(f"Start data validation with config: {data_validation_config}")
            data_validation_artifact = data_validation.initiate_data_validation()
            logging.info(f"Data validation completed with artifact: {data_validation_artifact}")
            return data_validation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def start_data_transformation(
        self, data_validation_artifact: DataValidationArtifact
    ) -> DataTransformationArtifact:
        try:
            data_transformation_config = DataTransformationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            data_transformation = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=data_transformation_config,
            )
            logging.info(f"Start data transformation with config: {data_transformation_config}")
            data_transformation_artifact = data_transformation.initiate_data_transformation()
            logging.info(
                f"Data transformation completed with artifact: {data_transformation_artifact}"
            )
            return data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            self.model_trainer_config: ModelTrainerConfig = ModelTrainerConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            model_trainer = ModelTrainer(
                model_trainer_config=self.model_trainer_config,
                data_transformation_artifact=data_transformation_artifact,
            )
            model_trainer_artifact = model_trainer.initiate_model_trainer()
            logging.info(f"Model trainer completed with artifact: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # Local artifacts directory -> S3 bucket
    def sync_artifacts_dir_to_s3(self):
        try:
            artifact_dir = getattr(
                self.training_pipeline_config,
                "artifacts_dir",
                getattr(self.training_pipeline_config, "artifact_dir", None),
            )
            if not artifact_dir or not os.path.exists(artifact_dir):
                raise FileNotFoundError(f"Artifacts directory not found: {artifact_dir}")

            aws_bucket_url = (
                f"s3://{TRAINING_BUCKET_NAME}/artifact/{self.training_pipeline_config.timestamp}"
            )
            logging.info(f"Syncing artifacts from {artifact_dir} to {aws_bucket_url}")
            self.s3_sync.sync_folder_to_s3(
                folder=artifact_dir,
                aws_bucket_url=aws_bucket_url,
            )
            logging.info("Artifacts synced to S3 successfully.")
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    # Local final_model directory -> S3 bucket
    def sync_saved_model_dir_to_s3(self):
        try:
            model_dir = getattr(
                self.training_pipeline_config,
                "model_dir",
                os.path.join("final_model"),
            )
            if not os.path.exists(model_dir):
                raise FileNotFoundError(f"Saved model directory not found: {model_dir}")

            aws_bucket_url = (
                f"s3://{TRAINING_BUCKET_NAME}/final_model/{self.training_pipeline_config.timestamp}"
            )
            logging.info(f"Syncing final model from {model_dir} to {aws_bucket_url}")
            self.s3_sync.sync_folder_to_s3(
                folder=model_dir,
                aws_bucket_url=aws_bucket_url,
            )
            logging.info("Saved model synced to S3 successfully.")
        except Exception as e:
            raise NetworkSecurityException(e, sys)

    def run_pipeline(self):
        try:
            data_ingestion_artifact = self.start_data_ingestion()
            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact=data_ingestion_artifact
            )
            data_transformation_artifact = self.start_data_transformation(
                data_validation_artifact=data_validation_artifact
            )
            model_trainer_artifact = self.start_model_trainer(
                data_transformation_artifact=data_transformation_artifact
            )

            self.sync_artifacts_dir_to_s3()
            self.sync_saved_model_dir_to_s3()

            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys)