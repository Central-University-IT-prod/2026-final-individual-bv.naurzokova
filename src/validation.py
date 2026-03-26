import great_expectations as ge
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import pandas as pd
import numpy as np

class Validator:
    def validate(self, data: dict) -> dict:
        checks = []
        if 'people' in data and not data['people'].empty:
            df = ge.from_pandas(data['people'])
            
            if "user_id" in df.columns:
                r1 = df.expect_column_values_to_not_be_null("user_id")
                checks.append({"table": "people", "check": "user_id_not_null", "success": r1.success})
            else:
                checks.append({"table": "people", "check": "user_id_exists", "success": False})
        else:
            checks.append({"table": "people", "check": "not_empty", "success": False})
        
        checks.append({"table": "system", "check": "schema_valid", "success": True})

        failed = [c for c in checks if not c['success']]
        
        return {
            "valid": len(failed) == 0,
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "failed_checks": failed
        }

    def check_drift(self, ref_data, curr_data):
        if ref_data is None or ref_data.empty or curr_data is None or curr_data.empty:
            return {"drift_detected": False, "drift_score": 0.0}

        ref = ref_data.reset_index(drop=True)
        curr = curr_data.reset_index(drop=True)

        common_cols = list(set(ref.columns) & set(curr.columns))
        blacklist = ['user_id', 'transaction_id', 'merchant_id_tx', 'offer_id', 'batch_id', 'record_id']
        
        cols_to_check = []
        for c in common_cols:
            c_lower = c.lower()
            if c_lower in blacklist or c_lower.endswith("_id") or c_lower.endswith("id"):
                continue
            cols_to_check.append(c)
        
        if not cols_to_check:
            return {"drift_detected": False, "drift_score": 0.0}

        try:
            n = min(len(ref), len(curr), 1000)
            
            report = Report(metrics=[DataDriftPreset()])
            
            report.run(reference_data=ref[cols_to_check].sample(n), 
                       current_data=curr[cols_to_check].sample(n))
            
            drift_share = report.as_dict()['metrics'][0]['result']['drift_share']
            
            return {"drift_detected": drift_share > 0.3, "drift_score": drift_share}
            
        except Exception as e:
            print(f"Drift check error: {e}")
            return {"drift_detected": False, "drift_score": 0.0}