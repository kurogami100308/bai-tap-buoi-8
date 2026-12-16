import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
X,y=load_iris(return_X_y=True)
X_tr,X_te,y_tr,y_te=train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
def knn_predict(x,k=5):
    d=np.sqrt(((X_tr-x)**2).sum(axis=1)); idx=np.argsort(d)[:k]; return np.bincount(y_tr[idx]).argmax()
p=np.array([knn_predict(x) for x in X_te]); print("kNN tu viet k=5:",round((p==y_te).mean(),3))
for k in (1,3,5,7,9,15):
    print(" sklearn kNN k=%d:"%k, round(KNeighborsClassifier(k).fit(X_tr,y_tr).score(X_te,y_te),3))
sc=StandardScaler().fit(X_tr)
mlp=MLPClassifier((16,8),max_iter=2000,random_state=0).fit(sc.transform(X_tr),y_tr)
pm=mlp.predict(sc.transform(X_te)); print("MLP:",round((pm==y_te).mean(),3)); print(confusion_matrix(y_te,pm))
print(confusion_matrix(y_te,p))
knn=KNeighborsClassifier(5)
for n,m in {"kNN":knn,"MLP":MLPClassifier((16,8),max_iter=2000,random_state=0)}.items():
    s=cross_val_score(m,StandardScaler().fit_transform(X),y,cv=5); print(n,"CV",round(s.mean(),3),round(s.std(),3))
