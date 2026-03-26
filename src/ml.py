import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from src.config import settings
import random
import logging

logger = logging.getLogger("ml")

class MLService:
    def __init__(self):
        self.model = None
        self.feature_names = []
        self.features_df = pd.DataFrame() 
        self.user_history = {} 
        self.activated_users = set() 

    def train(self, features: pd.DataFrame, data: dict):
        activations = data.get('offer_activation', pd.DataFrame())
        
        if activations.empty or 'user_id' not in activations.columns:
            logger.warning("No activations found. Skipping training.")
            return 0.0
        
        if 'offer_id' in activations.columns:
            self.activated_users = set(
                zip(activations['user_id'].astype(int), activations['offer_id'].astype(int))
            )
            
        pos = activations[['user_id']].copy()
        pos['target'] = 1
        
        seens = data.get('offer_seens', pd.DataFrame())
        
        if not seens.empty and 'user_id' in seens.columns:
            neg = seens[['user_id']].copy()
            neg['target'] = 0
        else:
            if not features.empty:
                all_uids = features.index.to_series()
                avail_neg = all_uids[~all_uids.isin(pos['user_id'])]
                if not avail_neg.empty:
                    n_sample = min(len(avail_neg), len(pos) * 3)
                    neg_uids = avail_neg.sample(n_sample, random_state=42)
                    neg = pd.DataFrame({'user_id': neg_uids.values})
                    neg['target'] = 0
                else:
                    return 0.0
            else:
                return 0.0
        
        train_set = pd.concat([pos, neg]).drop_duplicates(subset=['user_id'], keep='first')
        train_data = train_set.merge(features, left_on='user_id', right_index=True, how='inner')
        
        if len(train_data) < 2:
            return 0.0

        X = train_data.drop(columns=['user_id', 'target'])
        y = train_data['target']
        
        if y.nunique() < 2:
            return 0.0

        self.feature_names = list(X.columns)
        
        try:
            self.model = CatBoostClassifier(**settings.CATBOOST_PARAMS)
            self.model.fit(X, y)
            preds = self.model.predict(X)
            accuracy = (preds == y).mean()
        except Exception as e:
            logger.error(f"CatBoost fit failed: {e}")
            return 0.0
        
        self.features_df = features
        return accuracy

    def predict(self, merchant_id: int, offer_id: int, top_n: int):
        if self.model is None or self.features_df.empty:
            return [], []

        all_users = self.features_df.index.values
        
        candidates = []
        for uid in all_users:
            uid_int = int(uid)
            
            if uid_int in self.user_history and merchant_id in self.user_history[uid_int]:
                continue
            
            if (uid_int, offer_id) in self.activated_users:
                continue
                
            candidates.append(uid_int)
            
        if not candidates:
            return [], []

        X_pred = self.features_df.loc[candidates]
        
        current_cols = set(X_pred.columns)
        model_cols = set(self.feature_names)
        
        for c in model_cols - current_cols:
            X_pred[c] = 0
        X_pred = X_pred[self.feature_names]
        
        probs = self.model.predict_proba(X_pred)[:, 1]
        
        user_scores = list(zip(candidates, probs))
        user_scores.sort(key=lambda x: x[1], reverse=True)
        
        top_results = user_scores[:top_n]
        reasons_list = []
        if top_results:
            try:
                importances = self.model.get_feature_importance()
                feat_imp_dict = dict(zip(self.feature_names, importances))
                
                top_user_id = top_results[0][0]
                user_feats = X_pred.loc[top_user_id]
                
                local_impacts = []
                for f in self.feature_names:
                    val = user_feats[f]
                    imp = val * feat_imp_dict.get(f, 0)
                    if abs(imp) > 0.0001:
                        local_impacts.append({"feature": f, "impact": float(imp)})
                
                local_impacts.sort(key=lambda x: abs(x['impact']), reverse=True)
                reasons_list = local_impacts[:3]
            except:
                pass 

        return top_results, reasons_list

    def update_history(self, history: dict):
        self.user_history = history