"""Small validation-only facts-model search; never reads test predictions."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
ROOT=Path(__file__).resolve().parent; os.chdir(ROOT)
import eswa_p0_fixes as exact
import run_methodology as rm

def metrics(y,p):
 return {"accuracy_pct":round(100*accuracy_score(y,p),3),"macro_f1_pct":round(100*f1_score(y,p,average="macro"),3),"balanced_accuracy_pct":round(100*balanced_accuracy_score(y,p),3)}

def main():
 df=exact.load_all_data_cached(); df=df[df.y_raw.astype(str).isin(("0","1"))].copy().reset_index(drop=True)
 years=df.year.astype(int).to_numpy(); y=df.y_raw.astype(int).to_numpy(); train=np.flatnonzero(years<=2005); val=np.flatnonzero((years>=2006)&(years<=2012))
 facts=[rm.Counter(rm.tokenize(t,2)) for t in df.facts.fillna("").astype(str)]
 vec=rm.FastTfidf(max_features=1800,min_df=3,ngram_max=2)
 Xtr=vec.fit_transform([facts[i] for i in train]); Xv=vec.transform([facts[i] for i in val]);
 candidates=[]
 for class_weight in (None,"balanced"):
  for C in (.01,.1,1,10,100,1000):
   model=LogisticRegression(C=C,class_weight=class_weight,solver="lbfgs",max_iter=300,random_state=42)
   model.fit(Xtr,y[train]); probs=model.predict_proba(Xv)[:,1]
   for threshold in np.arange(.30,.701,.01):
    pred=(probs>=threshold).astype(int)
    candidates.append({"C":C,"class_weight":class_weight,"threshold":round(float(threshold),2),"validation":metrics(y[val],pred)})
 candidates.sort(key=lambda x:(x["validation"]["macro_f1_pct"],x["validation"]["balanced_accuracy_pct"],x["validation"]["accuracy_pct"]),reverse=True)
 base=pd.read_csv(ROOT/"outputs/e10_facts_only_predictions.csv",dtype=str,keep_default_na=False)
 base["pred"]=base.llama31_pred.map(rm.parse_recovered).map(lambda v:int(v) if v in ("0","1") else 0)
 valdf=df.iloc[val][["document_id"]].merge(base[["document_id","pred"]],on="document_id",validate="one_to_one")
 report={"split":"fit <=2005; select on 2006-2012; test years >=2013 not used/read","n_train":int(len(train)),"n_validation":int(len(val)),"facts_only_nyayarag_e10_validation":metrics(y[val],valdf.pred.to_numpy(dtype=int)),"features":"NyayaRAG reproduction TF-IDF facts only (max_features 1800, min_df 3, unigrams+bigrams)","search":"logistic C in [0.01,0.1,1,10,100,1000], class_weight None/balanced, threshold 0.30-0.70 by 0.01; rank validation macro-F1 then balanced accuracy then accuracy","selected":candidates[0],"next_5":candidates[1:6],"validation_best_score_is_not_test_evidence":True}
 (ROOT/"outputs/facts_validation_model_selection.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
 print(json.dumps(report,indent=2))
if __name__=="__main__":main()
