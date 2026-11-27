import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, accuracy_score
from concurrent.futures import ThreadPoolExecutor
st.set_page_config(page_title='AlphaRadar AI',page_icon='📡',layout='wide')
@st.cache_data(ttl=900,show_spinner=False)
def prices(symbol):
    return yf.Ticker(symbol).history(period='10y',auto_adjust=True)
@st.cache_data(ttl=1800,show_spinner=False)
def research(symbol):
    t=yf.Ticker(symbol)
    try: info=t.info
    except Exception: info={}
    try: news=t.news
    except Exception: news=[]
    return info,news

def features(d):
    c=d.Close; r=c.pct_change(); v=d.Volume
    x=pd.DataFrame(index=d.index)
    for n in [1,5,20,60,200]: x[f'return_{n}']=c.pct_change(n)
    for n in [20,50,200]: x[f'ma_{n}']=c/c.rolling(n).mean()-1
    x['volatility']=r.rolling(20).std()*np.sqrt(252)
    x['volume_ratio']=v/v.rolling(20).mean()
    gain=r.clip(lower=0).rolling(14).mean(); loss=(-r.clip(upper=0)).rolling(14).mean()
    x['rsi']=100-100/(1+gain/(loss+1e-10))
    x['drawdown']=c/c.rolling(252).max()-1
    return x.replace([np.inf,-np.inf],np.nan)

def analyze(symbol,h):
    d=prices(symbol)
    if d.empty: raise ValueError('No price history')
    x=features(d); future=d.Close.shift(-h)/d.Close-1
    data=x.assign(target=(future>0).astype(int),future=future).dropna()
    if len(data)<500 or x.iloc[-1].isna().any(): raise ValueError('Insufficient clean history')
    # Chronological holdout with a horizon-sized purge to prevent label overlap.
    split=int(len(data)*.75); train=data.iloc[:split-h]; test=data.iloc[split:]
    if len(train)<250 or len(test)<30 or train.target.nunique()<2: raise ValueError('Insufficient training history')
    cols=list(x.columns)
    model=RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=20,random_state=42,n_jobs=1)
    model.fit(train[cols],train.target); p=model.predict_proba(test[cols])[:,1]
    # Nonoverlapping holdout observations for evaluation.
    idx=np.arange(0,len(test),h); y=test.target.to_numpy()[idx]; pp=p[idx]
    base=float(train.target.mean()); brier=brier_score_loss(y,pp); baseline=brier_score_loss(y,np.full(len(y),base))
    acc=accuracy_score(y,pp>=.5)
    model.fit(data[cols],data.target)
    prob=float(model.predict_proba(x.iloc[[-1]])[0,1]); last=x.iloc[-1]
    return dict(symbol=symbol,price=float(d.Close.iloc[-1]),asof=str(d.index[-1].date()),prob=prob,accuracy=acc,brier=brier,baseline=baseline,n=len(y),vol=float(last.volatility),rsi=float(last.rsi),momentum=float(last.return_20),history=d,base=base,importance=pd.Series(model.feature_importances_,index=cols).sort_values(ascending=False))

st.title('📡 AlphaRadar AI')
st.caption('US + Canadian equity research • Experimental machine learning • No automated trading')
st.warning('Research only. Model scores are uncalibrated estimates, not reliable probabilities or investment advice. Free data may be delayed or incomplete.')
market=st.sidebar.selectbox('Market',['Both','US','Canada'])
default={'Both':'AAPL, MSFT, NVDA, AMD, SHOP.TO, RY.TO, ENB.TO','US':'AAPL, MSFT, NVDA, AMD, SPY','Canada':'SHOP.TO, RY.TO, ENB.TO, TD.TO, CNQ.TO'}
raw=st.sidebar.text_area('Tickers (Canadian listings use .TO or .V)',default[market],key=market)
window=st.sidebar.selectbox('Prediction horizon',['Next trading day','5 trading days','10 trading days','3 months','6 months','12 months'])
h=dict(zip(['Next trading day','5 trading days','10 trading days','3 months','6 months','12 months'],[1,5,10,63,126,252]))[window]
symbols=list(dict.fromkeys(s.strip().upper() for s in raw.split(',') if s.strip()))[:20]
if st.sidebar.button('Run research scan',type='primary'):
    results=[]; errors=[]
    def run(s):
        try:return analyze(s,h),None
        except Exception as e:return None,f'{s}: {e}'
    with st.spinner('Downloading history and training individual models…'):
        with ThreadPoolExecutor(max_workers=3) as pool:
            for result,error in pool.map(run,symbols):
                if result:results.append(result)
                if error:errors.append(error)
    st.session_state['scan']=(results,errors,window)
if 'scan' in st.session_state:
    results,errors,used=st.session_state['scan']; st.subheader(f'Scan results — {used}')
    for e in errors:st.warning(e)
    if results:
        results=sorted(results,key=lambda a:a['prob'],reverse=True)
        table=pd.DataFrame([{'Ticker':a['symbol'],'Last close (local currency)':round(a['price'],2),'Model up score':round(a['prob']*100,1),'Holdout accuracy %':round(a['accuracy']*100,1),'Holdout samples':a['n'],'Beats baseline Brier':a['brier']<a['baseline'],'Annualized volatility %':round(a['vol']*100,1),'Data date':a['asof']} for a in results])
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.download_button('Export scan CSV',table.to_csv(index=False),'alpharadar.csv')
        s=st.selectbox('Deep research', [a['symbol'] for a in results]); a=next(a for a in results if a['symbol']==s)
        c1,c2,c3=st.columns(3); c1.metric('Model up score',f"{a['prob']:.1%}");c2.metric('Historical training up rate',f"{a['base']:.1%}");c3.metric('RSI',f"{a['rsi']:.1f}")
        if a['n']<30 or a['brier']>=a['baseline']:st.warning('Weak validation evidence: too few independent test observations or model did not beat the historical base-rate forecast.')
        st.line_chart(a['history'].Close.tail(252)); st.caption('Adjusted historical close, listing currency')
        st.write(f"Holdout Brier loss: {a['brier']:.3f}; baseline: {a['baseline']:.3f}. Lower is better. Nonoverlapping evaluation observations: {a['n']}.")
        st.subheader('Model feature importance');st.bar_chart(a['importance'])
        info,news=research(s)
        st.subheader('Company fundamentals (context, not model inputs)')
        st.write({k:info.get(k,'Unavailable') for k in ['longName','currency','marketCap','trailingPE','forwardPE','revenueGrowth','profitMargins','debtToEquity','earningsGrowth']})
        st.subheader('Recent news and potential catalysts (manual review)')
        for item in news[:15]:
            n=item.get('content',item); title=n.get('title','Untitled'); url=(n.get('canonicalUrl') or {}).get('url') or n.get('link'); date=n.get('pubDate',''); st.write(title, date)
            if url and url.startswith(('https://','http://')):st.markdown(f'[Read source]({url})')
        if not news:st.info('No news returned by provider.')
        st.markdown(f'[Yahoo Finance research](https://finance.yahoo.com/quote/{s}/) · [SEC EDGAR](https://www.sec.gov/edgar/search/) · [SEDAR+](https://www.sedarplus.ca/)')
else:st.info('Choose a market and horizon, then run a research scan.')
