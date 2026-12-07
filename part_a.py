"""Part A: audit, clean, persist and query the synthetic exports."""
from pathlib import Path
import sqlite3, pandas as pd
ROOT=Path(__file__).parent

def main():
    """Create cleaned CSVs, SQLite tables and execute the four required analytical queries."""
    raw=ROOT/'data/raw'; clean=ROOT/'data/clean'; clean.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(raw/'subscribers.csv'); r=pd.read_csv(raw/'recharges.csv'); p=pd.read_csv(raw/'plans.csv')
    print('AUDIT subscribers',s.shape,'duplicates',s.duplicated().sum(),'missing',s.isna().sum().to_dict())
    print('AUDIT recharges',r.shape,'duplicates',r.duplicated().sum(),'missing',r.isna().sum().to_dict())
    s=s.drop_duplicates().copy(); city={'bangalore':'Bengaluru','bengaluru':'Bengaluru','bombay':'Mumbai','mumbai':'Mumbai','madras':'Chennai','chennai':'Chennai','calcutta':'Kolkata','kolkata':'Kolkata','new delhi':'Delhi','delhi':'Delhi','hyd':'Hyderabad','hyderabad':'Hyderabad','pune':'Pune'}
    s['city']=s.city.astype(str).str.strip().str.lower().map(city); s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[~s.age.between(10,100),'age']=pd.NA
    s['next_cycle_recharge_inr']=pd.to_numeric(s.next_cycle_recharge_inr,errors='coerce')
    r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy(); r['status']=r.status.astype(str).str.strip().str.lower()
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    bad=r.amount_inr.isna(); lookup=s.set_index('subscriber_id').monthly_recharge_inr; r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(lookup)
    r['recharge_date']=pd.to_datetime(r.recharge_date).dt.strftime('%Y-%m-%d')
    s.to_csv(clean/'subscribers.csv',index=False); r.to_csv(clean/'recharges.csv',index=False); p.to_csv(clean/'plans.csv',index=False)
    db=ROOT/'data/tataplay.db'; db.parent.mkdir(exist_ok=True)
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,if_exists='replace',index=False); r.to_sql('recharges',con,if_exists='replace',index=False); p.to_sql('plans',con,if_exists='replace',index=False)
    q=(ROOT/'sql/queries.sql').read_text()
    with sqlite3.connect(db) as con:
        for i,stmt in enumerate([x.strip() for x in q.split(';') if x.strip()],1):
            df=pd.read_sql_query(stmt,con); print(f'QUERY {i}\n',df.head(12).to_string(index=False))
    print('CLEAN',len(s),len(r),'rebuilt_amounts',int(bad.sum()),'churn',int(s.churned.sum()),'successful_sum',int(r.loc[r.status.eq('success'),'amount_inr'].sum()))
if __name__=='__main__': main()
