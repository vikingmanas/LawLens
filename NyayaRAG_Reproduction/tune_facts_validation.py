"""Select facts-only model on pre-2013 training/validation years only."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
import eswa_p0_fixes as exact
from run_methodology import parse_recovered

def scores(y,p):
    return {"accuracy_pct":round(100*accuracy_score(y,p),3),"macro_f1_pct":round(100*f1_score(y,p,average="macro"),3),"balanced_accuracy_pct":round(100*balanced_accuracy_score(y,p),3)}

def main():
    df=exact.load_all_data_cached()
    df=df[df.y_raw.astype(str).isin(("0","1"))].copy().reset_index(drop=True)
    years=df.year.astype(int).to_numpy(); y=df.y_raw.astype(int).to_numpy()
    tr=np.flatnonzero(years<=2005); va=np.flatnonzero((years>=2006)&(years<=2012))
    facts=df.facts.fillna("").astype(str).tolist()
    # Fit all vocabularies on training years only.
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True,norm="l2")
    Xwtr=word.fit_transform([facts[i] for i in tr]); Xwva=word.transform([facts[i] for i in va])
    char=TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,max_features=120000,sublinear_tf=True,norm="l2")
    Xctr=char.fit_transform([facts[i] for i in tr]); Xcva=char.transform([facts[i] for i in va])
    Xbothtr=hstack([Xwtr,Xctr],format="csr"); Xbothva=hstack([Xwva,Xcva],format="csr")
    candidates=[]
    for view,Xtr,Xva in (("word",Xwtr,Xwva),("word+char",Xbothtr,Xbothva)):
      for cw in (None,"balanced"):
       for C in (0.1,1,10):
        model=LogisticRegression(C=C,class_weight=cw,solver="liblinear",max_iter=2000,random_state=42)
        model.fit(Xtr,y[tr]); probs=model.predict_proba(Xva)[:,1]
        for threshold in np.arange(.30,.701,.01):
          pred=(probs>=threshold).astype(int)
          candidates.append({"model":"logistic","view":view,"C":C,"class_weight":cw,"threshold":round(float(threshold),2),"validation":scores(y[va],pred)})
       for C in (.1,1,10):
        model=LinearSVC(C=C,class_weight=cw,random_state=42)
        model.fit(Xtr,y[tr]); margins=model.decision_function(Xva)
        for threshold in (0.0,):
          pred=(margins>=threshold).astype(int)
          candidates.append({"model":"linear_svc","view":view,"C":C,"class_weight":cw,"threshold":threshold,"validation":scores(y[va],pred)})
    # Select by validation macro-F1; accuracy and balanced accuracy are tie-breakers.
    candidates.sort(key=lambda c:(c["validation"]["macro_f1_pct"],c["validation"]["balanced_accuracy_pct"],c["validation"]["accuracy_pct"]),reverse=True)
    e=pd.read_csv(ROOT/"outputs/e10_facts_only_predictions.csv",dtype=str,keep_default_na=False)
    e["pred"]=e.llama31_pred.map(parse_recovered).map(lambda v:int(v) if v in ("0","1") else 0)
    val_ids=set(df.iloc[va].document_id.astype(str)); em=df.iloc[va][["document_id"]].merge(e[["document_id","pred"]],on="document_id",validate="one_to_one")
    val_y=df.iloc[va].y_raw.astype(int).to_numpy()
    report={"selection_protocol":"All model/vectorizer fitting uses years <=2005. Candidate and threshold selection uses years 2006-2012 only, ranking macro-F1 then balanced accuracy then accuracy. Test years >=2013 are not loaded into candidate selection.","n_train":int(len(tr)),"n_validation":int(len(va)),"baseline_e10_facts_validation":scores(val_y,em.pred.to_numpy(dtype=int)),"selected_candidate":candidates[0],"top_10_validation_candidates":candidates[:10],"candidate_count":len(candidates),"caveat":"Validation selection is not a final test. A new untouched external/chronological test cohort is required for confirmatory superiority claims."}
    out=ROOT/"outputs/facts_validation_model_selection.json"; out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
