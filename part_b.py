"""Part B: leakage-safe churn modelling, tuning, threshold selection and scoring."""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
import joblib
from features import build_features,NUMERIC,CATEGORICAL,FEATURES
ROOT=Path(__file__).parent

def make_preprocessor():
    """Create numeric and categorical preprocessing fitted only inside model training."""
    return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),NUMERIC),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),CATEGORICAL)])

def cost(y,p,t):
    """Calculate business cost for a binary alert threshold."""
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); return 1200*fn+300*fp

def main():
    """Train and evaluate churn models; save the selected pipeline and test scores."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv')
    d=build_features(s,r); X=d[FEATURES]; y=d.churned.astype(int)
    X_tv,X_test,y_tv,y_test,idx_tv,idx_test=train_test_split(X,y,d.index,test_size=.2,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val,idx_train,idx_val=train_test_split(X_tv,y_tv,idx_tv,test_size=.25,stratify=y_tv,random_state=42)
    print('SPLITS',len(X_train),len(X_val),len(X_test),'CHURN',y_train.sum(),y_val.sum(),y_test.sum())
    # Leakage demonstration
    leakcols=FEATURES+['closure_request_logged','next_cycle_recharge_inr']; leakdata=d.copy(); leakdata['closure_request_logged']=s.closure_request_logged; leakdata['next_cycle_recharge_inr']=s.next_cycle_recharge_inr
    Xl=leakdata[leakcols]; Xlt,Xlv=Xl.loc[idx_train],Xl.loc[idx_val]
    leakcat=CATEGORICAL+['closure_request_logged']; leaknum=NUMERIC+['next_cycle_recharge_inr']
    lp=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),leaknum),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),leakcat)])
    lm=Pipeline([('prep',lp),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(Xlt,y_train)
    print('LEAKAGE',accuracy_score(y_val,lm.predict(Xlv)),f1_score(y_val,lm.predict(Xlv)))
    prep=make_preprocessor(); base=Pipeline([('prep',prep),('model',LogisticRegression(max_iter=1000))])
    lr=clone(base).fit(X_train,y_train); print('LOGISTIC',accuracy_score(y_val,lr.predict(X_val)),precision_score(y_val,lr.predict(X_val)),recall_score(y_val,lr.predict(X_val)),f1_score(y_val,lr.predict(X_val)))
    for name,tree in [('TREE',DecisionTreeClassifier(random_state=42)),('RF',RandomForestClassifier(n_estimators=100,random_state=42))]:
        m=Pipeline([('prep',make_preprocessor()),('model',tree)]).fit(X_train,y_train); print(name,'train_acc',accuracy_score(y_train,m.predict(X_train)),'val_f1',f1_score(y_val,m.predict(X_val)))
    for depth in range(1,11):
        m=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]).fit(X_train,y_train)
        print('DEPTH',depth,accuracy_score(y_train,m.predict(X_train)),f1_score(y_val,m.predict(X_val)))
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    lgrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},scoring='f1',cv=cv,n_jobs=-1).fit(X_train,y_train)
    fgrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},scoring='f1',cv=cv,n_jobs=-1).fit(X_train,y_train)
    print('GRID LR',lgrid.best_params_,lgrid.best_score_,lgrid.cv_results_['std_test_score'][lgrid.best_index_]); print('GRID RF',fgrid.best_params_,fgrid.best_score_,fgrid.cv_results_['std_test_score'][fgrid.best_index_])
    fnames=fgrid.best_estimator_.named_steps['prep'].get_feature_names_out(); fimp=fgrid.best_estimator_.named_steps['model'].feature_importances_
    print('RF_IMPORTANCE_TOP5',sorted(zip(fnames,fimp),key=lambda z:-z[1])[:5])
    lnames=lgrid.best_estimator_.named_steps['prep'].get_feature_names_out(); lcoef=lgrid.best_estimator_.named_steps['model'].coef_[0]
    print('LR_COEFFICIENTS',[(n,float(c)) for n,c in zip(lnames,lcoef) if any(k in n for k in ['support_calls_90d','tenure_months','n_failed_6m'])])
    choices=[]
    for name,model in [('rf',fgrid.best_estimator_),('lr',lgrid.best_estimator_)]:
        pv=model.predict_proba(X_val)[:,1]; curve=[(cost(y_val.to_numpy(),pv,t),t) for t in np.arange(.10,.901,.05)]; c,t=min(curve); choices.append((c,name,t,model)); print('THRESHOLD',name,'cost',c,'threshold',t)
    # Apply each model's validation-selected threshold once to the untouched test set.
    test_results={}
    for val_cost,model_name,t,model in choices:
        ptest=model.predict_proba(X_test)[:,1]; pr=(ptest>=t).astype(int); tn0,fp0,fn0,tp0=confusion_matrix(y_test,pr,labels=[0,1]).ravel()
        test_results[model_name]={'tn':int(tn0),'fp':int(fp0),'fn':int(fn0),'tp':int(tp0),'precision':precision_score(y_test,pr,zero_division=0),'recall':recall_score(y_test,pr,zero_division=0),'f1':f1_score(y_test,pr,zero_division=0),'cost':int(1200*fn0+300*fp0),'probability':ptest}
        print('TEST_MODEL',model_name,'threshold',t,'CM',tn0,fp0,fn0,tp0,'precision',test_results[model_name]['precision'],'recall',test_results[model_name]['recall'],'f1',test_results[model_name]['f1'],'cost',test_results[model_name]['cost'])
    _,name,threshold,selected=min(choices,key=lambda x:x[0]); pt=test_results[name]['probability']; pred=(pt>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
    selected.threshold_=float(threshold); selected.model_name_=name
    transformed=selected.named_steps['prep'].transform(X_test)
    dense=transformed.toarray() if hasattr(transformed,'toarray') else np.asarray(transformed)
    assert np.isfinite(dense).all(), 'Preprocessing left missing/non-finite values'
    joblib.dump(selected,out/'churn_model.joblib'); reloaded=joblib.load(out/'churn_model.joblib'); assert np.array_equal(selected.predict(X_test),reloaded.predict(X_test)) and np.array_equal(selected.predict_proba(X_test),reloaded.predict_proba(X_test))
    scores=pd.DataFrame({'subscriber_id':d.loc[idx_test,'subscriber_id'].values,'churn_probability':pt,'churned':y_test.values}); scores.to_csv(out/'test_scores.csv',index=False)
    # store feature schema and validation artifacts for downstream
    print('TEST SAVED',len(scores),'threshold',threshold,'class_balance',y.mean())
if __name__=='__main__': main()
