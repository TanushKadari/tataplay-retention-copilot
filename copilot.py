"""Retention brief writer joining SQL facts, saved churn model, segments and policy retrieval."""
from pathlib import Path
import sqlite3,json
from typing import Literal
import numpy as np,pandas as pd,joblib
from pydantic import BaseModel,ValidationError
from llm_client import call_llm
from rag import retrieve,load_chunks,build_chroma_collection
from features import build_features,FEATURES
ROOT=Path(__file__).parent
POLICY_DOCS=load_chunks()
POLICY_COLLECTION=build_chroma_collection(POLICY_DOCS)
class RetentionBrief(BaseModel):
    """Validated recommendation returned by the retention brief generator."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def build_brief(subscriber_id):
    """Build, validate and return one policy-grounded retention brief for a subscriber."""
    scores=pd.read_csv(ROOT/'outputs/retention_priority.csv'); row=scores[scores.subscriber_id.eq(subscriber_id)].iloc[0]
    model=joblib.load(ROOT/'outputs/churn_model.joblib')
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        sub=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?',(con),params=(subscriber_id,))
        hist=pd.read_sql_query('SELECT * FROM recharges WHERE subscriber_id=?',(con),params=(subscriber_id,))
        facts=pd.read_sql_query("SELECT COALESCE(SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END),0) n_failed_6m FROM recharges WHERE subscriber_id=? AND recharge_date BETWEEN '2025-10-01' AND '2026-03-31'",con,params=(subscriber_id,)).iloc[0]
    sub=sub.replace({None:np.nan}); hist=hist.replace({None:np.nan})
    x=build_features(sub,hist)[FEATURES].replace({None:np.nan})
    rescored=float(model.predict_proba(x)[0,1]); probability=float(row.churn_probability); assert round(rescored,4)==round(probability,4),(rescored,probability)
    band='High' if probability>=.40 else ('Medium' if probability>=.20 else 'Low')
    seg=pd.read_csv(ROOT/'outputs/segments.csv').set_index('subscriber_id').loc[subscriber_id,'segment_name']
    tenure=int(sub.iloc[0].tenure_months); nfail=int(facts.n_failed_6m)
    docs=retrieve(f'retention offer for a {band} risk subscriber with {tenure} months tenure and {nfail} failed recharges',3,records=POLICY_DOCS,collection=POLICY_COLLECTION)
    context='\n\n'.join(f"[{d['source']}]\n{d['text']}" for d in docs)
    user=f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {nfail}\nsegment: {seg}\n\nPOLICY CONTEXT:\n{context}"
    messages=[{'role':'system','content':'RETENTION BRIEF. Reply with one JSON object only. Use only the policy context; do not invent policy.'},{'role':'user','content':user}]
    for attempt in range(3):
        raw=call_llm(messages)
        try:
            brief=RetentionBrief.model_validate_json(raw)
            if brief.subscriber_id!=subscriber_id or brief.risk_band!=band or brief.policy_source not in {p.name for p in (ROOT/'data/policies').glob('*.txt')}: raise ValueError('Consistency check failed')
            return {'subscriber_id':subscriber_id,'risk_band':band,'tenure_months':tenure,'failed_recharges_6m':nfail,'segment':seg,'churn_probability':probability,'brief':brief.model_dump(),'attempts':attempt+1}
        except Exception as e:
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])
    raise RuntimeError(f'Unable to validate retention brief for {subscriber_id}')

def main():
    """Generate JSONL briefs for all 15 subscribers in the priority file."""
    ids=pd.read_csv(ROOT/'outputs/retention_priority.csv').subscriber_id
    with (ROOT/'outputs/retention_briefs.jsonl').open('w') as f:
        for sid in ids: f.write(json.dumps(build_brief(sid))+'\n')
    print('Wrote retention briefs:',len(ids))
if __name__=='__main__': main()
