"""Fixed temporal evidence diagnostics; no labels, poses, or fitting parameters."""
import numpy as np


def temporal_scores(beta, ages, tau=4.0):
    beta=np.asarray(beta,dtype=np.float64);ages=np.asarray(ages,dtype=np.float64)
    if beta.ndim!=2 or beta.shape[0]!=4 or beta.shape[1]<1 or ages.shape!=(3,):
        raise ValueError('Expected current plus three historical score vectors and three ages')
    if not np.isfinite(beta).all() or (beta<0).any() or (beta>1).any() or not np.isfinite(ages).all() or (ages<=0).any() or tau<=0:
        raise ValueError('Scores must be finite probabilities and history strictly past')
    eps=np.finfo(np.float64).eps;x=np.clip(beta,eps,1-eps);z=np.log(x)-np.log1p(-x)
    w=np.exp(-ages/tau);w=w/w.sum()
    return {'current-msgv':z[0], 'latest-history':z[1+int(np.argmin(ages))],
        'history-mean-logit':z[1:].mean(0),'history-recency-logit':(z[1:]*w[:,None]).sum(0),
        'equal-current-history-logit':.5*z[0]+.5*z[1:].mean(0)}


def pairwise_auc(score, good):
    """Within-query positive/negative ranking concordance, half credit for ties."""
    score=np.asarray(score,float);good=np.asarray(good,bool)
    if score.shape!=good.shape or not np.isfinite(score).all():raise ValueError('Aligned finite scores required')
    if not good.any() or good.all():return None
    delta=score[good,None]-score[~good][None,:]
    return float(((delta>0)+.5*(delta==0)).mean())
