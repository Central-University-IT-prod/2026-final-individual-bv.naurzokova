import boto3
import pandas as pd
import io
from botocore.client import Config
from src.config import settings

class MinIOStorage:
    def __init__(self):
        self.s3 = boto3.client('s3',
                               endpoint_url=settings.S3_ENDPOINT,
                               aws_access_key_id=settings.S3_ACCESS_KEY,
                               aws_secret_access_key=settings.S3_SECRET_KEY,
                               config=Config(signature_version='s3v4'))
        self._ensure_bucket()

    def _ensure_bucket(self):
        try:
            self.s3.create_bucket(Bucket=settings.BUCKET_NAME)
        except:
            pass

    def save_batch(self, version: str, table: str, batch_id: int, data: list):
        if not data:
            return
        df = pd.DataFrame(data)
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        key = f"{version}/{table}/{batch_id}.parquet"
        self.s3.put_object(Bucket=settings.BUCKET_NAME, Key=key, Body=buffer.getvalue())

    def load_table(self, version: str, table: str) -> pd.DataFrame:
        paginator = self.s3.get_paginator('list_objects_v2')
        prefix = f"{version}/{table}/"
        dfs = []
        try:
            for page in paginator.paginate(Bucket=settings.BUCKET_NAME, Prefix=prefix):
                if 'Contents' not in page:
                    continue
                for obj in page['Contents']:
                    resp = self.s3.get_object(Bucket=settings.BUCKET_NAME, Key=obj['Key'])
                    dfs.append(pd.read_parquet(io.BytesIO(resp['Body'].read())))
        except Exception as e:
            print(f"Error loading {table}: {e}")
            return pd.DataFrame()
        
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)