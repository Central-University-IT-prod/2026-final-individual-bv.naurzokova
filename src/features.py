import pandas as pd
import numpy as np
import logging

logger = logging.getLogger("features")

class FeatureEngineer:
    def __init__(self):
        self.feature_names = []

    def compute_features(self, data: dict) -> pd.DataFrame:

        if 'people' not in data or data['people'].empty:
             return pd.DataFrame()
        
        users = data['people'].copy()
        
        if 'user_id' in users.columns:
            users['user_id'] = pd.to_numeric(users['user_id'], errors='coerce')
            users = users.dropna(subset=['user_id'])
            users['user_id'] = users['user_id'].astype(int)
        else:
            return pd.DataFrame()

        for col in ['age_bucket', 'gender_cd', 'region']:
            if col in users.columns:
                dummies = pd.get_dummies(users[col], prefix=col)
                users = pd.concat([users, dummies], axis=1)
                users.drop(columns=[col], inplace=True)

        if 'transaction' in data and not data['transaction'].empty:
            tx = data['transaction'].copy()
            if 'amount_bucket' in tx.columns:
                 tx['amount_val'] = tx['amount_bucket'].astype(str).apply(len) 
            else:
                 tx['amount_val'] = 1
            aggs = {'amount_val': 'sum'}
            
            if 'merchant_id_tx' in tx.columns:
                aggs['merchant_id_tx'] = 'nunique'
            
            if 'transaction_id' in tx.columns:
                aggs['transaction_id'] = 'count'
                count_col = 'transaction_id'
            else:
                tx['cnt'] = 1
                aggs['cnt'] = 'count'
                count_col = 'cnt'
            
            if 'online_transaction_flg' in tx.columns:
                 tx['is_online'] = (tx['online_transaction_flg'] == 'Y').astype(int)
                 aggs['is_online'] = 'mean'

            if 'user_id' in tx.columns:
                tx['user_id'] = pd.to_numeric(tx['user_id'], errors='coerce')
                tx_agg = tx.groupby('user_id').agg(aggs)
                
                rename_dict = {
                    'merchant_id_tx': 'unique_merchants',
                    'amount_val': 'total_spend_proxy',
                    count_col: 'tx_count',
                    'is_online': 'online_share'
                }
                tx_agg = tx_agg.rename(columns=rename_dict)
                
                users = users.merge(tx_agg, on='user_id', how='left').fillna(0)

        if 'receipts' in data and not data['receipts'].empty:
            rc = data['receipts'].copy()
            
            if 'user_id' in rc.columns:
                 rc['user_id'] = pd.to_numeric(rc['user_id'], errors='coerce')
            
            if 'items_count' in rc.columns:
                rc['items_count'] = pd.to_numeric(rc['items_count'], errors='coerce').fillna(0)
            else:
                rc['items_count'] = 1
            
            if 'category_name' in rc.columns:
                top_cats = rc['category_name'].astype(str).value_counts().head(20).index
                rc_top = rc[rc['category_name'].isin(top_cats)]
                
                cat_pivot = pd.pivot_table(rc_top, index='user_id', columns='category_name', 
                                         values='items_count', aggfunc='sum', fill_value=0)
                
                cat_pivot.columns = [f"cat_{str(c)[:10]}" for c in cat_pivot.columns]
                
                cat_pivot = cat_pivot.div(cat_pivot.sum(axis=1), axis=0).fillna(0)
                
                users = users.merge(cat_pivot, on='user_id', how='left').fillna(0)

        if 'segments' in data and not data['segments'].empty:
            if 'segment' in data['segments'].columns and 'user_id' in data['segments'].columns:
                seg = data['segments'][['user_id', 'segment']].drop_duplicates()
                seg['val'] = 1
                seg_pivot = seg.pivot(index='user_id', columns='segment', values='val').fillna(0)
                seg_pivot.columns = [f"seg_{c}" for c in seg_pivot.columns]
                users = users.merge(seg_pivot, on='user_id', how='left').fillna(0)

        if 'user_id' in users.columns:
            users.set_index('user_id', inplace=True)
        return users.fillna(0)

    def get_user_merchant_history(self, data: dict) -> dict:
        history = {}
        if 'transaction' not in data or 'merchant' not in data:
            return history

        try:
            merchants = data['merchant'][['merchant_id_offer', 'brand_dk']].dropna()
            merchants['brand_dk'] = pd.to_numeric(merchants['brand_dk'], errors='coerce')
            brand_map = merchants.groupby('brand_dk')['merchant_id_offer'].apply(set).to_dict()
            
            if 'brand_dk' in data['transaction'].columns and 'user_id' in data['transaction'].columns:
                tx = data['transaction'][['user_id', 'brand_dk']].dropna()
                tx['brand_dk'] = pd.to_numeric(tx['brand_dk'], errors='coerce')
                tx['user_id'] = pd.to_numeric(tx['user_id'], errors='coerce')
                
                user_brands = tx.groupby('user_id')['brand_dk'].apply(set)
                
                for uid, brands in user_brands.items():
                    blocked = set()
                    for b in brands:
                        if b in brand_map:
                            blocked.update(brand_map[b])
                    if blocked:
                        history[int(uid)] = blocked
        except Exception as e:
            logger.error(f"Error building history: {e}")
            
        return history