"""Post hoc second application (plan: posthoc_pima_plan.txt). 240 runs on the Pima Indians diabetes data."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import hashlib, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss

F = 'data_pima/pima-indians-diabetes.csv'
SHA = hashlib.sha256(open(F, 'rb').read()).hexdigest()
D = pd.read_csv(F, header=None).values.astype(float)
X0, y = D[:, :8], D[:, 8].astype(int)
MISS = [1, 2, 3, 4, 5]
MODELS = {
    'LR': lambda s: LogisticRegression(C=1.0, max_iter=2000),
    'NB': lambda s: GaussianNB(),
    'KNN': lambda s: KNeighborsClassifier(n_neighbors=15),
    'DT': lambda s: DecisionTreeClassifier(max_depth=4, random_state=s),
    'RF': lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=1),
    'GB': lambda s: HistGradientBoostingClassifier(random_state=s),
    'SVM': lambda s: SVC(kernel='rbf', probability=True, random_state=s),
    'MLP': lambda s: MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=s),
}


def prep(Xtr, Xte):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for j in MISS:
        Xtr[Xtr[:, j] == 0, j] = np.nan; Xte[Xte[:, j] == 0, j] = np.nan
        med = np.nanmedian(Xtr[:, j]); Xtr[np.isnan(Xtr[:, j]), j] = med; Xte[np.isnan(Xte[:, j]), j] = med
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


rows = []
for split in range(10):
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=split)
    Xtr, Xte = prep(X0[itr], X0[ite])
    for seed in range(3):
        for name, mk in MODELS.items():
            m = mk(seed)
            t0 = time.perf_counter(); m.fit(Xtr, y[itr]); t1 = time.perf_counter()
            p = m.predict_proba(Xte)[:, 1]; t2 = time.perf_counter()
            rows.append(dict(model=name, split=split, seed=seed, auc=roc_auc_score(y[ite], p),
                             bacc=balanced_accuracy_score(y[ite], (p >= 0.5).astype(int)), brier=brier_score_loss(y[ite], p),
                             train_s=t1 - t0, pred_ms_per_1000=(t2 - t1) * 1000 / len(ite) * 1000))
    print('split', split, 'done', flush=True)
R = pd.DataFrame(rows); os.makedirs('results_pima', exist_ok=True)
R.to_csv('results_pima/pima_runs.csv', index=False, float_format='%.10g')
json.dump(dict(sha256=SHA, n=int(len(y)), positives=int(y.sum()), n_test=len(ite)), open('results_pima/pima_data.json', 'w'), indent=1)
print(R.groupby('model')[['auc', 'bacc', 'brier', 'train_s', 'pred_ms_per_1000']].mean().round(4).to_string())
