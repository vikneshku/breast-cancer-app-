import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.linear_model import LogisticRegression as LR
from sklearn import metrics as M

FEATURES = ["Age","Menopause","Tumor_Size","Inv_Nodes","Breast","Metastasis","Breast_Quadrant","History"]
KEYS = ["age","menopause","tumorsize","invnodes","breast","metastasis","breastquadrant","history"]

def load(path):
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    norm = {"".join(c for c in str(n).lower() if c.isalpha()).replace("tumour","tumor").replace("cm",""): n for n in df.columns}
    target = norm.get("diagnosisresult") or norm.get("diagnosis")
    missing = [f for f,k in zip(FEATURES,KEYS) if k not in norm] + ([] if target else ["Diagnosis Result"])
    if missing: raise ValueError("Missing columns: " + ", ".join(missing))
    d = df[[norm[k] for k in KEYS]+[target]].copy(); d.columns = FEATURES+["y"]
    d = d.replace(r"^\s*(#|\?|)\s*$", np.nan, regex=True).dropna()
    maps = {}
    for f in FEATURES:
        num = pd.to_numeric(d[f], errors="coerce")
        if num.isna().any():
            cats = sorted(d[f].astype(str).str.strip().unique())
            maps[f] = cats; d[f] = d[f].astype(str).str.strip().map(cats.index)
        else: d[f] = num
    label = d.y.astype(str).str.strip().str.lower()
    if not set(label) <= {"benign","malignant"}: raise ValueError("Diagnosis must be Benign or Malignant")
    return d[FEATURES].to_numpy(float), (label=="malignant").astype(int).to_numpy(), maps

def gwo(fit, rng, wolves=10, iters=40):
    P = rng.random((wolves,8)); best = [(-1,P[0])]*3; hist=[]
    for t in range(iters):
        for p in P:
            s = fit(p>.5)
            for i in range(3):
                if s > best[i][0]:
                    best = (best[:i]+[(s,p.copy())]+best[i:])[:3]; break
        a = 2-2*t/iters
        moves = []
        for _,L in best:
            A = 2*a*rng.random(P.shape)-a; C = 2*rng.random(P.shape)
            moves.append(L - A*np.abs(C*L-P))
        P = np.clip(sum(moves)/3,0,1); hist.append(best[0][0])
    return best[0][1]>.5, hist

def ga(fit, rng, size=20, gens=40):
    P = rng.random((size,8))>.5; hist=[]
    for _ in range(gens):
        s = np.array([fit(c) for c in P]); elite = P[s.argmax()].copy(); hist.append(s.max())
        pick = lambda: P[max(rng.choice(size,2,replace=False), key=lambda i:s[i])]
        new = [elite]
        while len(new)<size:
            c = pick().copy()
            if rng.random()<.8:
                k = rng.integers(1,8); c[k:] = pick()[k:]
            new.append(c ^ (rng.random(8)<.1))
        P = np.array(new)
    s = [fit(c) for c in P]
    return P[int(np.argmax(s))], hist

def scores(y, p, prob):
    tn,fp,fn,tp = M.confusion_matrix(y,p,labels=[0,1]).ravel()
    fpr,tpr,_ = M.roc_curve(y,prob); mse = M.mean_squared_error(y,p)
    return dict(accuracy=M.accuracy_score(y,p), recall=M.recall_score(y,p,zero_division=0),
      specificity=tn/(tn+fp), precision=M.precision_score(y,p,zero_division=0), f1=M.f1_score(y,p,zero_division=0),
      rmse=mse**.5, mse=mse, mcc=M.matthews_corrcoef(y,p), kappa=M.cohen_kappa_score(y,p), auc=M.auc(fpr,tpr),
      cm=[int(tn),int(fp),int(fn),int(tp)], roc=[fpr.tolist(),tpr.tolist()])

def dnn(a, ya, b):
    import tensorflow as tf
    from tensorflow.keras import layers as L, callbacks as C
    tf.keras.utils.set_random_seed(42)
    m = tf.keras.Sequential([tf.keras.Input((8,)), L.Dense(128,"relu"), L.BatchNormalization(), L.Dropout(.3),
        L.Dense(64,"relu"), L.BatchNormalization(), L.Dropout(.2), L.Dense(32,"relu"), L.Dense(1,"sigmoid")])
    m.compile("adam","binary_crossentropy",metrics=["accuracy"])
    x,v,yx,yv = train_test_split(a,ya,test_size=.15,stratify=ya,random_state=42)
    h = m.fit(x,yx,validation_data=(v,yv),batch_size=8,epochs=100,verbose=0,callbacks=[
        C.EarlyStopping(patience=15,restore_best_weights=True), C.ReduceLROnPlateau(patience=8,factor=.5)])
    return m.predict(b,verbose=0).ravel(), {k:[float(i) for i in v] for k,v in h.history.items()}

def run(X, y, corrected):
    tr,te = train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42)
    ref = X[tr] if corrected else X
    lo,span = ref.min(0), np.where(np.ptp(ref,axis=0)==0,1,np.ptp(ref,axis=0))
    Z = (X-lo)/span; a,b,ya,yb = Z[tr],Z[te],y[tr],y[te]
    out = {"models":{}, "selection":{}, "n":len(y), "test":len(te)}
    def evaluate(name, model, cols):
        model.fit(a[:,cols],ya); prob = model.predict_proba(b[:,cols])[:,1]
        out["models"][name] = scores(yb, model.predict(b[:,cols]), prob); return model
    every = np.ones(8,bool)
    base = {"SVM (Linear)":SVC(kernel="linear",C=.01,probability=True,random_state=42),
      "SVM (RBF)":SVC(C=.1,probability=True,random_state=42),
      "Random Forest":RF(10,max_depth=3,random_state=42), "KNN":KNN(15),
      "Decision Tree":DT(max_depth=3,random_state=42), "Logistic Regression":LR(C=.01),
      "Control: linear SVM C=10, all 8":SVC(kernel="linear",C=10,probability=True,random_state=42),
      "Control: RBF SVM C=10, all 8":SVC(C=10,probability=True,random_state=42)}
    for n,m in base.items(): evaluate(n,m,every)
    best = None
    for name,search,kernel in [("SVM+GWO",gwo,"linear"),("SVM+GA",ga,"rbf")]:
        cache = {}
        def fit(mask):
            k = tuple(mask)
            if k not in cache:
                if not any(k): cache[k]=0
                elif corrected: cache[k]=cross_val_score(SVC(kernel=kernel,C=10),a[:,mask],ya,cv=5).mean()
                else: cache[k]=SVC(kernel=kernel,C=10).fit(a[:,mask],ya).score(b[:,mask],yb)
            return cache[k]
        mask,hist = search(fit, np.random.default_rng(42))
        model = evaluate(name, SVC(kernel=kernel,C=10,probability=True,random_state=42), mask)
        out["selection"][name] = {"features":[f for f,s in zip(FEATURES,mask) if s], "history":[float(h) for h in hist]}
        if name=="SVM+GWO": best = dict(model=model, mask=mask, lo=lo, span=span)
    try:
        prob,out["dnn_history"] = dnn(a,ya,b)
        out["models"]["DNN"] = scores(yb,(prob>.5).astype(int),prob)
    except ImportError: out["warning"] = "TensorFlow is not installed, so the DNN was skipped."
    rf = RF(100,random_state=42).fit(a if corrected else Z, ya if corrected else y)
    out["importance"] = dict(zip(FEATURES, rf.feature_importances_.tolist()))
    return out, best
