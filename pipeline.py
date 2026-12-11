import io, time, zipfile, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
SEED=42
COLUMNS=['engine_id','cycle']+[f'setting_{i}' for i in range(1,4)]+[f'sensor_{i}' for i in range(1,22)]

excluded_sensors = [1, 5, 6, 10, 16, 18, 19]

sensor_cols = [
    f"sensor_{i}"
    for i in range(1, 22)
    if i not in excluded_sensors
]

WINDOW = 5

def engineer_features(df):
    df = df.copy()
    df = df.sort_values(["engine_id", "cycle"])

    groups = df.groupby("engine_id", sort=False)

    for sensor in sensor_cols:

        df[f"{sensor}_mean5"] = groups[sensor].transform(
            lambda s: s.rolling(
                WINDOW, min_periods=1
            ).mean()
        )

        df[f"{sensor}_std5"] = groups[sensor].transform(
            lambda s: s.rolling(
                WINDOW, min_periods=2
            ).std().fillna(0)
        )

    return df

features = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + sensor_cols
    + [f"{s}_mean5" for s in sensor_cols]
    + [f"{s}_std5" for s in sensor_cols]
)


model_spaces = {

    "Decision Tree": {
        "max_depth": [5, 8, 12, 16],
        "min_samples_leaf": [2, 5, 10],
        "min_samples_split": [2, 5, 10]
    },

    "Random Forest": {
        "n_estimators": [100, 150, 200],
        "max_depth": [8, 12, 16],
        "min_samples_leaf": [1, 2, 4],
        "max_features": [0.7, 1.0]
    },

    "SVR": {
        "C": [10, 50, 100, 200],
        "epsilon": [1, 5, 10],
        "gamma": ["scale", 0.01, 0.05]
    }
}

def build_model(name, params):

    if name == "Decision Tree":
        return DecisionTreeRegressor(
            **params,
            random_state=SEED
        )

    elif name == "Random Forest":
        return RandomForestRegressor(
            **params,
            random_state=SEED,
            n_jobs=-1
        )

    elif name == "SVR":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(
                kernel="rbf",
                **params
            ))
        ])

    raise ValueError("Unknown algorithm: " + name)


def read_data(name, raw, count):
    d=pd.read_csv(io.BytesIO(raw), sep=',' if name.lower().endswith('.csv') else r'\s+', header=None).dropna(axis=1,how='all')
    d=d.apply(pd.to_numeric,errors='coerce')
    if len(d) and d.iloc[0].isna().all(): d=d.iloc[1:]
    if d.empty or d.shape[1]!=count or not np.isfinite(d.to_numpy()).all(): raise ValueError(f'{name}: expected {count} numeric columns without missing values')
    d=d.reset_index(drop=True)
    if count==26:
        d.columns=COLUMNS
        for c in ['engine_id','cycle']:
            if (d[c]<=0).any() or (d[c]%1!=0).any(): raise ValueError(f'Invalid {c}')
        if d.duplicated(['engine_id','cycle']).any(): raise ValueError('Duplicate engine/cycle records')
    return d

def prepare(train,test):
    train=train.copy(); train['RUL_true']=train.groupby('engine_id').cycle.transform('max')-train.cycle
    train['RUL_target']=train.RUL_true.clip(upper=125)
    return engineer_features(train).reset_index(drop=True), engineer_features(test).reset_index(drop=True)

def fit_models(train, candidates, progress):
    X=train[features]; y=train.RUL_target; rng=np.random.default_rng(SEED)
    folds=[]
    for ti,vi in GroupKFold(3).split(X,y,train.engine_id):
        rows=[]
        for _,g in train.iloc[vi].groupby('engine_id'):
            target=rng.integers(20,101); rows.append(g.iloc[[np.argmin(abs(g.RUL_true.to_numpy()-target))]])
        folds.append((ti,pd.concat(rows)))
    results=[]; done=0
    for name,space in model_spaces.items():
        trials=[]
        for params in ParameterSampler(space,n_iter=candidates,random_state=SEED):
            scores=[]; start=time.perf_counter()
            for ti,v in folds:
                m=build_model(name,params); m.fit(X.iloc[ti],y.iloc[ti]); pred=np.maximum(0,m.predict(v[features])); a=v.RUL_true
                scores.append([mean_absolute_error(a,pred),np.sqrt(mean_squared_error(a,pred)),r2_score(a,pred) if len(a)>1 and a.nunique()>1 else np.nan])
                done+=1; progress(done/(9*candidates),f'{name}: validation fit {done}/{9*candidates}')
            z=np.array(scores); trials.append(dict(Algorithm=name,MAE=z[:,0].mean(),RMSE=z[:,1].mean(),RMSE_Std=z[:,1].std(),R2=z[:,2].mean(),Params=params,Seconds=time.perf_counter()-start))
        results.append(min(trials,key=lambda x:x['RMSE']))
    table=pd.DataFrame(results).sort_values('RMSE').reset_index(drop=True); best=table.iloc[0]; model=build_model(best.Algorithm,best.Params); progress(1.,'Fitting selected model on all training records'); model.fit(X,y)
    return model,best.Algorithm,table

def evaluate(model,test,labels):
    last=test.groupby('engine_id').tail(1).sort_values('engine_id').reset_index(drop=True)
    if len(last)!=len(labels) or not np.array_equal(last.engine_id,np.arange(1,len(labels)+1)) or (labels<0).any(): raise ValueError('RUL labels must match sequential test engine IDs in ascending order')
    pred=np.maximum(0,model.predict(last[features])); result=pd.DataFrame(dict(Engine_ID=last.engine_id,Observed_Cycles=last.cycle,Actual_RUL=labels,Predicted_RUL=pred,Absolute_Error=abs(pred-labels)))
    return last,result
