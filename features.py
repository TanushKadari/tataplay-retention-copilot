"""Shared feature construction for churn training and retention scoring."""
import pandas as pd
SNAPSHOT = pd.Timestamp('2026-03-31')
NUMERIC = ['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL = ['city','plan_id','payment_mode','auto_renew']
FEATURES = NUMERIC + CATEGORICAL

def build_features(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
    """Return one prediction-time feature row per subscriber using six-month recharge history."""
    r = recharges.copy()
    r['recharge_date'] = pd.to_datetime(r['recharge_date'])
    r = r[(r.recharge_date <= SNAPSHOT) & (r.recharge_date >= SNAPSHOT - pd.DateOffset(months=6))]
    rows=[]
    for sid,g in r.groupby('subscriber_id'):
        ok=g[g.status.eq('success')]
        rows.append({'subscriber_id':sid,'n_success_6m':len(ok),'n_failed_6m':int(g.status.eq('failed').sum()),'recency_days':(SNAPSHOT-ok.recharge_date.max()).days if len(ok) else float('nan')})
    agg=pd.DataFrame(rows,columns=['subscriber_id','n_success_6m','n_failed_6m','recency_days'])
    out=subscribers.merge(agg,on='subscriber_id',how='left')
    out[['n_success_6m','n_failed_6m']]=out[['n_success_6m','n_failed_6m']].fillna(0)
    return out
