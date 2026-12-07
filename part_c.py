"""Part C: subscriber segmentation, spend prediction and revenue-at-risk ranking."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
import joblib
from features import build_features
ROOT=Path(__file__).parent

def main():
    """Fit K-means and spend regressors, then create the top-15 priority list."""
    out=ROOT/'outputs'; s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv'); scores=pd.read_csv(out/'test_scores.csv')
    cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; sc=StandardScaler(); Z=sc.fit_transform(s[cols])
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); print('KMEANS',k,round(km.inertia_,1),round(silhouette_score(Z,km.labels_),3))
    k=4; km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); s['segment_id']=km.labels_
    prof=s.groupby('segment_id').agg(size=('subscriber_id','size'),tenure=('tenure_months','mean'),hours=('hours_watched_per_week','mean'),recharge=('monthly_recharge_inr','mean'),churn=('churned','mean')).round(2); print('PROFILE\n',prof)
    names={}
    for sid,row in prof.iterrows(): names[sid]='Premium' if row.recharge==prof.recharge.max() else ('At-Risk' if row.churn==prof.churn.max() else ['Value Seekers','Engaged Families','Steady Viewers'][len(names)%3])
    s['segment_name']=s.segment_id.map(names); s[['subscriber_id','segment_id','segment_name']].to_csv(out/'segments.csv',index=False)
    sample=np.array([[4,15,520]]); ds=np.linalg.norm(km.cluster_centers_-sc.transform(sample),axis=1); print('NEW_ASSIGN',ds,ds.argmin(),km.predict(sc.transform(sample)))
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr(); print('CORRELATIONS\n',corr.round(3))
    # spend model among retained customers
    d=build_features(s,r); retained=d[d.churned.eq(0)].copy(); feat=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']; X=retained[feat]; y=retained.next_cycle_recharge_inr
    Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42)
    alphas=[.001,.01,.1,.5,1,2,3,10,30,100]
    for label,est in [('Linear',LinearRegression()),('Ridge',Ridge()),('Lasso',Lasso(max_iter=10000))]:
        if label=='Linear':
            cv_r2=float(cross_val_score(Pipeline([('scale',StandardScaler()),('model',est)]),Xt,yt,cv=5,scoring='r2').mean())
            model=Pipeline([('scale',StandardScaler()),('model',est)]).fit(Xt,yt); alpha='n/a'; print(label,'cv_r2',cv_r2)
        else:
            grid=GridSearchCV(Pipeline([('scale',StandardScaler()),('model',est)]),{'model__alpha':alphas},cv=5,scoring='r2',n_jobs=-1).fit(Xt,yt); model=grid.best_estimator_; alpha=grid.best_params_['model__alpha']; print(label,'alpha',alpha,'cv_r2',grid.best_score_)
        yp=model.predict(Xv); print(label,'test',r2_score(yv,yp),mean_absolute_error(yv,yp),mean_squared_error(yv,yp)**.5)
        if label=='Ridge': ridge=model
        if label=='Lasso': print('LASSO_COEFS',dict(zip(feat,model.named_steps['model'].coef_)))
    # Coefficient stability on five reproducible 80% subsamples of the training rows.
    lin_coefs=[]; ridge_coefs=[]
    for seed in range(5):
        xs=Xt.sample(frac=.8,random_state=seed); ys=yt.loc[xs.index]
        for estimator,store in [(LinearRegression(),lin_coefs),(Ridge(alpha=30),ridge_coefs)]:
            pipe=Pipeline([('scale',StandardScaler()),('model',estimator)]).fit(xs,ys)
            store.append(pipe.named_steps['model'].coef_[feat.index('hours_watched_per_week')])
    print('STABILITY',np.std(lin_coefs),np.std(ridge_coefs),'linear_coefficients',lin_coefs,'ridge_coefficients',ridge_coefs)
    # prediction on all test rows, including churners, for method demonstration
    allfeat=build_features(s,r).set_index('subscriber_id'); xt=allfeat.loc[scores.subscriber_id,feat]; spend=ridge.predict(xt)
    priority=scores.copy(); priority['predicted_next_recharge_inr']=spend; priority['revenue_at_risk_inr']=priority.churn_probability*spend
    priority=priority.merge(s[['subscriber_id','segment_name']],on='subscriber_id').sort_values('revenue_at_risk_inr',ascending=False).head(15)
    priority=priority[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']]; priority.to_csv(out/'retention_priority.csv',index=False)
    print('PRIORITY_SUM',priority.revenue_at_risk_inr.sum(),'CHURNED',priority.churned.sum())
if __name__=='__main__': main()
