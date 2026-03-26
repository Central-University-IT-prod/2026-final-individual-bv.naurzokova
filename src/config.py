import os

class Config:
    S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "http://minio:9000")
    S3_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
    S3_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")
    BUCKET_NAME = os.getenv("MINIO_BUCKET", "raw-data")
    MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    
    DRIFT_THRESHOLD = 0.3  
    MIN_DATA_ROWS = 5
    
    CATBOOST_PARAMS = {
        'iterations': 500,
        'depth': 4,              
        'learning_rate': 0.1,     
        'l2_leaf_reg': 1,         
        'loss_function': 'Logloss',
        'verbose': False,
        'allow_writing_files': False,
        'random_seed': 42        
    }

settings = Config()