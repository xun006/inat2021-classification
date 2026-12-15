"""Interchangeable weighted-BCE logistic/9→32→16→1 heads."""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np


def average_precision_score(y, scores):
    """Non-interpolated AP with score ties grouped, identical to sklearn AP."""
    y=np.asarray(y);scores=np.asarray(scores)
    order=np.argsort(-scores,kind='stable'); yy=y[order]; ss=scores[order]
    ends=np.r_[np.flatnonzero(np.diff(ss))+1,len(ss)]
    tp=np.cumsum(yy)[ends-1]; recall=tp/y.sum(); precision=tp/ends
    return float(np.sum(np.diff(np.r_[0.,recall])*precision))


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x):
        mean, std = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
        return cls(mean, np.where(std < 1e-12, 1.0, std))

    def transform(self, x):
        return ((x-self.mean)/self.scale).astype(np.float32)


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -np.asarray(x, dtype=float)))


def predict(parameters, x):
    h = np.asarray(x, dtype=float)
    for i,(weight,bias) in enumerate(zip(parameters['weights'],parameters['biases'])):
        h = h@np.asarray(weight)+np.asarray(bias)
        if i < len(parameters['weights'])-1:
            h = np.maximum(h,0)
    return sigmoid(h.reshape(-1))


def fit_logistic(x, y, val_x, val_y, settings, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    alpha = float((len(y)-y.sum())/y.sum())
    history, best, best_ap = [], None, -1.0
    grid = settings.get('c_grid',[0.1,1.,10.])
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError('c_grid must contain positive finite regularization strengths')
    for c in grid:
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            clf = LogisticRegression(C=float(c), class_weight={0:1.,1:alpha},
                                     solver='lbfgs', max_iter=int(settings.get('max_iter',2000)),
                                     random_state=seed)
            clf.fit(x,y)
        parameters = {'weights':[clf.coef_.T.tolist()], 'biases':[clf.intercept_.tolist()]}
        ap = float(average_precision_score(val_y,predict(parameters,val_x)))
        history.append({'C':float(c),'validation_error_auprc':ap,'iterations':int(clf.n_iter_[0])})
        if ap > best_ap:
            best_ap,best = ap,dict(parameters=parameters,selected={'C':float(c)})
    return dict(**best, history=history, pos_weight=alpha)


def fit_mlp(x, y, val_x, val_y, settings, seed):
    # Import only when requested: cache-only logistic fitting needs no torch.
    import random
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device(settings.get('device','cpu'))
    net=nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1)).to(device)
    alpha=float((len(y)-y.sum())/y.sum())
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(alpha,device=device))
    optimizer=torch.optim.AdamW(net.parameters(),lr=float(settings.get('lr',1e-3)),
                               weight_decay=float(settings.get('weight_decay',1e-4)))
    loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(y,dtype=torch.float32)),
                      batch_size=int(settings.get('batch_size',512)),shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    history,best_ap,best,stale=[], -1.,None,0
    epochs=int(settings.get('epochs',100)); patience=int(settings.get('patience',10))
    if epochs < 1 or patience < 1: raise ValueError('epochs/patience must be positive')
    for epoch in range(epochs):
        net.train(); loss_total=0.
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(net(xb).flatten(),yb)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward(); optimizer.step(); loss_total+=float(loss.detach())*len(xb)
        layers=[layer for layer in net if isinstance(layer,nn.Linear)]
        params={'weights':[l.weight.detach().cpu().numpy().T.tolist() for l in layers],
                'biases':[l.bias.detach().cpu().numpy().tolist() for l in layers]}
        ap=float(average_precision_score(val_y,predict(params,val_x)))
        history.append({'epoch':epoch+1,'train_weighted_bce':loss_total/len(y),'validation_error_auprc':ap})
        if ap>best_ap:
            best_ap,best,stale=ap,dict(parameters=params,selected={'epoch':epoch+1}),0
        else: stale+=1
        if stale>=patience: break
    return dict(**best,history=history,pos_weight=alpha)


DETECTORS={'logistic':fit_logistic,'mlp':fit_mlp}


def fit_detector(kind,x,y,val_x,val_y,settings,seed):
    for yy in (y,val_y):
        if set(np.unique(yy))!={0,1}: raise ValueError('Training and calibration both need errors and correct samples')
    if x.ndim!=2 or val_x.ndim!=2 or x.shape[1]!=val_x.shape[1] or not np.isfinite(x).all() or not np.isfinite(val_x).all():
        raise ValueError('Invalid detector features')
    scaler=Standardizer.fit(x)
    result=DETECTORS[kind](scaler.transform(x),y,scaler.transform(val_x),val_y,settings,seed)
    result.update(kind=kind,scaler={'mean':scaler.mean.tolist(),'scale':scaler.scale.tolist()},seed=seed,
                  selection_metric='calibration Error-AUPRC',
                  trainable_parameters=sum(np.asarray(v).size for group in ('weights','biases') for v in result['parameters'][group]))
    return result


def predict_detector(model,x):
    s=model['scaler']
    return predict(model['parameters'],Standardizer(np.asarray(s['mean']),np.asarray(s['scale'])).transform(x))
