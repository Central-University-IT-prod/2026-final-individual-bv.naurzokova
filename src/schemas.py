from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from typing import List, Any, Dict, Optional
import re

class BatchRequest(BaseModel):
    version: str
    table: str
    batch_id: int
    total_batches: int
    records: List[Dict[str, Any]]

    model_config = ConfigDict(protected_namespaces=())

    @field_validator('records', mode='before')
    @classmethod
    def clean_garbage(cls, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cleaned = []
        for rec in records:
            new_rec = {}
            for k, v in rec.items():
                clean_k = k.strip().replace('\n', '').replace('\r', '')
                
                if isinstance(v, str):
                    clean_v = re.sub(r'[\n\r]+', '', v).strip()
                    new_rec[clean_k] = clean_v
                else:
                    new_rec[clean_k] = v
            cleaned.append(new_rec)
        return cleaned

class CommitRequest(BaseModel):
    version: str

class LookalikeRequest(BaseModel):
    merchant_id: int
    offer_id: int
    top_n: int = Field(..., ge=1, le=1000)

class AudienceItem(BaseModel):
    user_id: int
    score: float

class ReasonItem(BaseModel):
    feature: str
    impact: float

class LookalikeResponse(BaseModel):
    merchant_id: int
    offer_id: int
    audience: List[AudienceItem]
    audience_size: int
    model_version: str
    reasons: List[ReasonItem]
    
    model_config = ConfigDict(protected_namespaces=())

class BatchLookalikeRequest(BaseModel):
    requests: List[LookalikeRequest]

class BatchLookalikeResponse(BaseModel):
    results: List[LookalikeResponse]