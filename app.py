import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io, zipfile, os, hashlib
from pipeline import *
from lime.lime_tabular import LimeTabularExplainer
st.set_page_config(page_title='EnginePulse | RUL Lab',page_icon='⚙️',layout='wide')
st.markdown('''<style>.stApp{background:radial-gradient(ellipse at top right,#12354a 0%,#0b1424 45%)} [data-testid="stMetric"]{background:#14263b;border:1px solid #28465c;border-radius:16px;padding:18px} [data-testid="stSidebar"]{background:#101d2e} .hero{padding:28px;border:1px solid #31566d;border-radius:20px;background:linear-gradient(110deg,#152d46,#103e48);margin-bottom:20px}.hero h1{margin:0;color:#e5f7ff}.hero p{color:#a6dbe5}</style><div class="hero"><p>ENGINEPULSE / PREDICTIVE MAINTENANCE LAB</p><h1>Self-Healing Machines</h1><p>Remaining useful life · Supervised learning · Explainable AI</p></div>''',unsafe_allow_html=True)
st.sidebar.title('⚙️ Control center')
st.sidebar.caption('NASA C-MAPSS • 46 features • 125-cycle training cap')
uploads=st.sidebar.file_uploader('Upload train, test and RUL files',type=['txt','csv','zip'],accept_multiple_files=True)
files={}
try:
    for f in uploads:
        if f.name.lower().endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                for m in z.infolist():
                    if not m.is_dir() and m.filename.lower().endswith(('.csv','.txt')):
                        if m.file_size>100_000_000: raise ValueError('Archive member too large')
                        files[m.filename]=z.read(m)
        else: files[f.name]=f.getvalue()
except Exception as e: st.error(str(e)); st.stop()
if len(files)<3:
    st.info('Upload three matching C-MAPSS files (or a ZIP) to begin. No fixed demo results are used.')
    a,b,c=st.columns(3)
    a.subheader('01 / Ingest'); a.write('Upload engine histories and ground-truth RUL.')
    b.subheader('02 / Learn'); b.write('Compare Decision Tree, Random Forest and SVR using engine-level validation.')
    c.subheader('03 / Explain'); c.write('Inspect individual engine predictions with LIME.')
    st.stop()
names=list(files)
def choose(label,key):
    matches=[i for i,n in enumerate(names) if key in os.path.basename(n).lower()]; return st.sidebar.selectbox(label,names,index=matches[0] if matches else 0)
a=choose('Training file','train'); b=choose('Testing file','test'); c=choose('RUL labels','rul')
if len({a,b,c})!=3: st.warning('Select three distinct files.'); st.stop()
try:
    train=read_data(a,files[a],26); test=read_data(b,files[b],26); labels=read_data(c,files[c],1).iloc[:,0].to_numpy()
    if len(labels)!=test.engine_id.nunique() or not np.array_equal(np.sort(test.engine_id.unique()),np.arange(1,len(labels)+1)) or (labels<0).any(): raise ValueError('RUL labels must match sequential test engine IDs.')
except Exception as e: st.error(str(e)); st.stop()
mode=st.sidebar.radio('Training mode',['Quick comparison (1 candidate)','Notebook experiment (3 candidates)'])
candidates=1 if mode.startswith('Quick') else 3
st.sidebar.warning('Training may take many minutes, especially SVR on FD004. Run locally for large datasets.')
key=hashlib.sha256(b''.join(hashlib.sha256(files[n]).digest() for n in [a,b,c])+str(candidates).encode()).hexdigest()
cols=st.columns(4)
for col,label,val in zip(cols,['Training records','Training engines','Test engines','Input features'],[len(train),train.engine_id.nunique(),test.engine_id.nunique(),len(features)]): col.metric(label,f'{val:,}')
with st.expander('Inspect uploaded data'): st.dataframe(train.head(20)); st.caption('Three operating settings and 21 sensors; rolling mean and standard deviation use five cycles.')
if st.sidebar.button('Train & evaluate',type='primary',use_container_width=True):
    st.session_state.pop('result',None)
    try:
        tr,te=prepare(train,test); bar=st.progress(0,text='Preparing validation')
        model,name,table=fit_models(tr,candidates,lambda x,t:bar.progress(x,text=t)); last,result=evaluate(model,te,labels)
        st.session_state['result']=(key,tr,model,name,table,last,result); bar.empty()
    except Exception as e: st.error(f'Training failed: {e}')
if 'result' not in st.session_state or st.session_state['result'][0]!=key: st.info('Select Train & evaluate to calculate fresh results.'); st.stop()
_,tr,model,name,table,last,result=st.session_state['result']; actual=result.Actual_RUL; pred=result.Predicted_RUL
rmse=np.sqrt(mean_squared_error(actual,pred)); baseline=np.sqrt(mean_squared_error(actual,np.full(len(actual),tr.RUL_target.mean())))
cols=st.columns(4)
for col,label,val in zip(cols,['Selected model','Test MAE (cycles)','Test RMSE (cycles)','Test R²'],[name,f'{mean_absolute_error(actual,pred):.2f}',f'{rmse:.2f}',f'{r2_score(actual,pred):.3f}' if len(actual)>1 else 'N/A']): col.metric(label,val)
t1,t2,t3=st.tabs(['Model arena','Engine explorer','Explainable AI'])
with t1:
    st.subheader('Engine-level cross-validation'); st.dataframe(table.drop(columns='Params'),hide_index=True)
    st.plotly_chart(px.bar(table,x='Algorithm',y='RMSE',error_y='RMSE_Std',color='Algorithm',template='plotly_dark'),use_container_width=True)
    st.caption('Validation samples target 20–100 remaining cycles; negative R² indicates poor performance relative to the validation mean.')
    st.write('Selected parameters:',table.iloc[0].Params)
    st.metric('Mean baseline RMSE',f'{baseline:.2f}')
    fig=px.scatter(result,x='Actual_RUL',y='Predicted_RUL',hover_data=['Engine_ID'],template='plotly_dark'); lim=max(actual.max(),pred.max()); fig.add_scatter(x=[0,lim],y=[0,lim],mode='lines',name='Perfect prediction',line=dict(dash='dash',color='orange')); st.plotly_chart(fig,use_container_width=True)
    st.caption('The training target is capped at 125 cycles. Tree predictions cannot exceed that cap.')
with t2:
    engine=st.selectbox('Select engine',result.Engine_ID.tolist()); row=result[result.Engine_ID==engine].iloc[0]; x,y,z=st.columns(3); x.metric('Observed cycles',int(row.Observed_Cycles)); y.metric('Predicted RUL',f'{row.Predicted_RUL:.2f}'); z.metric('Actual RUL',f'{row.Actual_RUL:.2f}')
    sensor=st.selectbox('Sensor history',sensor_cols); st.plotly_chart(px.line(test[test.engine_id==engine].sort_values('cycle'),x='cycle',y=sensor,template='plotly_dark'),use_container_width=True)
    st.dataframe(result,hide_index=True); st.download_button('Download predictions',result.to_csv(index=False),'rul_predictions.csv','text/csv'); st.download_button('Download comparison',table.to_csv(index=False),'comparison.csv','text/csv')
with t3:
    st.subheader('Local prediction explanation'); eid=st.selectbox('Engine to explain',result.Engine_ID.tolist(),key='lime_engine'); idx=result.index[result.Engine_ID==eid][0]
    st.write(f'Actual: {actual.iloc[idx]:.2f} cycles · Predicted: {pred.iloc[idx]:.2f} cycles')
    if st.button('Generate LIME explanation'):
        with st.spinner('Calculating local feature contributions…'):
            exp=LimeTabularExplainer(tr[features].to_numpy(),feature_names=features,mode='regression',random_state=42)
            e=exp.explain_instance(last.loc[idx,features].to_numpy(dtype=float),lambda v:np.maximum(0,model.predict(pd.DataFrame(v,columns=features))),num_features=10,num_samples=1000)
            st.session_state['lime_result']=(key,eid,pd.DataFrame(e.as_list(),columns=['Condition','Contribution']),e.score)
    saved=st.session_state.get('lime_result')
    if saved and saved[:2]==(key,eid):
        d=saved[2].sort_values('Contribution'); fig=go.Figure(go.Bar(x=d.Contribution,y=d.Condition,orientation='h',marker_color=['#ef6464' if v<0 else '#30cda2' for v in d.Contribution])); fig.update_layout(template='plotly_dark',height=480,xaxis_title='Local contribution (cycles)'); st.plotly_chart(fig,use_container_width=True); st.write(f'Local surrogate R²: {saved[3]:.3f}'); st.dataframe(d,hide_index=True)
    st.caption('LIME is a local approximation, not a causal explanation or an accuracy improvement. This is an academic demonstration, not a certified maintenance system.')
