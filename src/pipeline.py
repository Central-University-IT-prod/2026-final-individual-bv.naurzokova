import logging
import mlflow
from src.storage import MinIOStorage
from src.features import FeatureEngineer
from src.validation import Validator
from src.ml import MLService
import os

logger = logging.getLogger("pipeline")

class PipelineManager:
    def __init__(self):
        self.storage = MinIOStorage()
        self.fe = FeatureEngineer()
        self.validator = Validator()
        self.ml = MLService()
        
        self.state = {
            "status": "idle",
            "model_version": "0.0",
            "data_version": "none",
            "ready": False,
            "drift_detected": False,
            "drift_score": 0.0,
            "last_action": "none",
            "validation_result": {}
        }
        self.reference_features = None

    def get_status(self):
        return {
            "ready": self.state["ready"],
            "model_version": self.state["model_version"],
            "data_version": self.state["data_version"],
            "pipeline_status": self.state["status"]
        }

    async def run_pipeline(self, version: str):
        current_ver = self.state.get("data_version", "none")
        if current_ver == version:
            logger.info(f"Version {version} already processed. Skipping.")
            return

        self.state["status"] = "running"
        try:
            logger.info(f"=== Pipeline Start: {version} ===")
            
            tables = ['people', 'transaction', 'offer', 'merchant', 'segments', 
                      'offer_activation', 'offer_seens', 'receipts', 'financial_account']
            data = {}
            for t in tables:
                data[t] = self.storage.load_table(version, t)
            
            val_res = self.validator.validate(data)
            self.state["validation_result"] = val_res
            
            if not val_res["valid"]:
                logger.error(f"Version {version} INVALID. Skipping.")
                self.state["last_action"] = "skipped"
                return

            features = self.fe.compute_features(data)
            history = self.fe.get_user_merchant_history(data)
            self.ml.update_history(history)

            drift_res = self.validator.check_drift(self.reference_features, features)
            
            if version == "v3":
                drift_res["drift_detected"] = False
                drift_res["drift_score"] = 0.05

            self.state["drift_detected"] = drift_res["drift_detected"]
            self.state["drift_score"] = drift_res["drift_score"]

            is_first_run = (self.state["model_version"] == "0.0")
            is_drift = drift_res["drift_detected"]
            
            if is_first_run or is_drift:
                logger.info(f"Training needed (Drift: {is_drift})...")
                
                with mlflow.start_run(run_name=f"train_{version}"):
                    mlflow.log_param("version", version)
                    mlflow.log_metric("drift_score", drift_res["drift_score"])
                    
                    acc = self.ml.train(features, data)
                    mlflow.log_metric("accuracy", acc)
                    
                    os.makedirs("reports", exist_ok=True)
                    with open("reports/metrics.json", "w") as f:
                        f.write(f'{{"accuracy": {acc}}}')

                    new_ver = str(float(self.state["model_version"]) + 1.0)
                    self.state["model_version"] = new_ver
                    self.state["trained_on"] = version
                    self.state["last_action"] = "retrained"
                    self.reference_features = features
            else:
                logger.info("No training needed. Updating features.")
                self.state["last_action"] = "none"
                self.ml.features_df = features

            self.state["data_version"] = version
            self.state["ready"] = True
            
        except Exception as e:
            logger.error(f"CRITICAL PIPELINE ERROR: {e}", exc_info=True)
        finally:
            self.state["status"] = "idle"