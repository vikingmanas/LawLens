"""Exploratory evaluation of validation-frozen facts model on the inspected test."""
import json, os, math
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
ROOT=Path(__file__).resolve().parent; os.chdir(ROOT)
import eswa_p0_fixes as exact
import run_methodology as rm

def met(y,p):return {"accuracy_pct":round(100*accuracy_score(y,p),3),"macro_f1_pct":round(100*f1_score(y,p,average="macro"),3),"balanced_accuracy_pct":round(100*balanced_accuracy_score(y,p),3)}
def mc(a,b):
 n=a+b
 return 1 if n==0 else min(1,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n)
def main():
 df=exact.load_all_data_cached();df=df[df.y_raw.astype(str).isin(("0","1"))].copy().reset_index(drop=True); y=df.y_raw.astype(int).to_numpy();yr=df.year.astype(int).to_numpy();tr=np.flatnonzero(yr<=2005);te=np.flatnonzero(yr>=2013)
 facts=[rm.Counter(rm.tokenize(t,2)) for t in df.facts.fillna("").astype(str)];vec=rm.FastTfidf(max_features=1800,min_df=3,ngram_max=2);Xtr=vec.fit_transform([facts[i] for i in tr]);Xte=vec.transform([facts[i] for i in te])
 model=LogisticRegression(C=1,class_weight=None,solver="lbfgs",max_iter=300,random_state=42);model.fit(Xtr,y[tr]);pred=(model.predict_proba(Xte)[:,1]>=.51).astype(int)
 base=pd.read_csv(ROOT/"outputs/e10_facts_only_predictions.csv",dtype=str,keep_default_na=False);base["pred"]=base.llama31_pred.map(rm.parse_recovered).map(lambda v:int(v) if v in ("0","1") else 0)
 sub=df.iloc[te][["document_id","y_raw"]].copy();sub["y_true"]=sub.y_raw.astype(int);sub["our_pred"]=pred;sub=sub.merge(base[["document_id","pred"]].rename(columns={"pred":"e10_pred"}),on="document_id",validate="one_to_one");y=sub.y_true.to_numpy();p=sub.our_pred.to_numpy();b=sub.e10_pred.to_numpy();c=p==y;d=b==y;a=int(np.sum(c&~d));z=int(np.sum(d&~c));rng=np.random.default_rng(310);da=[];df1=[]
 for _ in range(10000):
  ix=rng.integers(0,len(y),len(y));da.append(100*(c[ix].mean()-d[ix].mean()));df1.append(100*(f1_score(y[ix],p[ix],average="macro")-f1_score(y[ix],b[ix],average="macro")))
 report={"evaluation":"Exploratory only: this test cohort was inspected in the earlier baseline comparison before this model was selected. Candidate settings were selected on validation years 2006-2012 only.","n_test":len(y),"our_validation_frozen_model":met(y,p),"nyayarag_repaired_e10_facts_only":met(y,b),"accuracy_difference_pp":round(met(y,p)["accuracy_pct"]-met(y,b)["accuracy_pct"],2),"macro_f1_difference_pp":round(met(y,p)["macro_f1_pct"]-met(y,b)["macro_f1_pct"],2),"paired_bootstrap_95_ci_accuracy_difference_pp":[round(float(x),2) for x in np.percentile(da,[2.5,97.5])],"paired_bootstrap_95_ci_macro_f1_difference_pp":[round(float(x),2) for x in np.percentile(df1,[2.5,97.5])],"our_only_correct":a,"e10_only_correct":z,"mcnemar_exact_two_sided_p":mc(a,z),"frozen_settings":{"features":"NyayaRAG facts-only TF-IDF 1800 unigram/bigrams","C":1,"threshold":.51}}
 (ROOT/"outputs/facts_frozen_candidate_test_exploratory.json").write_text(json.dumps(report,indent=2),encoding="utf-8");sub.drop(columns="y_raw").to_csv(ROOT/"outputs/facts_frozen_candidate_test_paired.csv",index=False);print(json.dumps(report,indent=2))
if __name__=="__main__":main()
