"""Check mean-preserving injection when Gaussian noise variance is inferred.

The inverse-gamma convention is p(s) proportional to s^(-a-1) exp(-b/s).
Parameter covariance is b/(a-1) Lambda^(-1), requiring a>1. Prediction
intervals use the Student-t quantile, not a Gaussian variance approximation.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg, stats

OUTPUT = Path(__file__).resolve().parent / "results"


def posterior(phi, y, precision, a0=2.0, b0=0.35**2):
    # Independent least-squares solve; b uses the residual-plus-prior form.
    augmented = np.vstack([phi, linalg.cholesky(precision, lower=False)])
    mu = linalg.lstsq(augmented, np.r_[y, np.zeros(phi.shape[1])])[0]
    lam = precision + phi.T @ phi
    b = b0 + 0.5*(np.sum((y-phi @ mu)**2) + mu @ precision @ mu)
    return mu, lam, a0+len(y)/2, float(b)


def check_identities():
    rng = np.random.default_rng(591203)
    errors = []
    for run in range(300):
        d = 1+run % 7
        n, k = d+8, 1 + run % (d+4)
        phi = rng.normal(size=(n,d))
        y = rng.normal(size=n)
        z = rng.normal(size=(k,d))
        if run % 3 == 0:
            z[:] = z[0]  # repeated rows exercise a rank-deficient injection
        precision = np.eye(d)*0.1
        mu, lam, a, b = posterior(phi,y,precision)
        null = linalg.null_space(z.T)
        r = null @ rng.normal(size=null.shape[1])
        r *= (0, 0.1, 1, 10)[run % 4]
        yp = z @ mu + r
        mp, lp, ap, bp = posterior(np.vstack([phi,z]),np.r_[y,yp],precision)
        np.testing.assert_allclose(mp,mu,rtol=1e-10,atol=2e-10)
        np.testing.assert_allclose(ap,a+k/2)
        np.testing.assert_allclose(bp,b+float(r@r)/2,rtol=1e-10,atol=1e-10)
        cov = b/(a-1)*linalg.inv(lam)
        covp = bp/(ap-1)*linalg.inv(lp)
        factor = (b+float(r@r)/2)/b*(a-1)/(a+k/2-1)
        np.testing.assert_allclose(covp,factor*b/(a-1)*linalg.inv(lam+z.T@z),rtol=1e-10,atol=1e-10)
        # Check the covariance ordering thresholds through generalized eigenvalues.
        e = linalg.eigvalsh(z.T@z,lam)
        transformed = linalg.eigvalsh(covp,cov)
        np.testing.assert_allclose(np.sort(transformed),np.sort(factor/(1+e)),rtol=1e-9,atol=1e-10)
        errors.append(float(np.max(np.abs(mp-mu))))
    return {"random_designs":300,"maximum_posterior_mean_error":max(errors),
            "checks":["posterior mean","inverse-gamma shape and scale", "parameter covariance",
                      "global contraction and expansion thresholds", "rank-deficient injections",
                      "zero-dimensional residual null spaces", "zero residuals"]}


def intervals(lam,a,b,test):
    leverage = np.einsum("ij,ji->i",test,linalg.solve(lam,test.T,assume_a="pos"))
    epistemic = b/(a-1)*leverage
    predictive = 2*stats.t.ppf(.975,2*a)*np.sqrt(b/a*(1+leverage))
    return epistemic,predictive


def main():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    checks=check_identities()
    rows=[]
    x_test=np.linspace(-2,2,401)
    test=np.column_stack([np.ones(len(x_test)),x_test])
    target=x_test>=1
    # Five colocated pairs cancel residual contributions at every chosen feature.
    xp=np.repeat(np.linspace(1,2,5),2)
    z=np.column_stack([np.ones(len(xp)),xp])
    for seed in range(200):
        rng=np.random.default_rng(seed)
        x=rng.uniform(-2,2,100)
        phi=np.column_stack([np.ones(len(x)),x])
        y=1+2*x+rng.normal(0,.35,len(x))
        mu,lam,a,b=posterior(phi,y,.1*np.eye(2))
        ep,pred=intervals(lam,a,b,test)
        for magnitude in (0.0,.35,1.05):
            r=np.tile([magnitude,-magnitude],5)
            yp=z@mu+r
            mp,lp,ap,bp=posterior(np.vstack([phi,z]),np.r_[y,yp],.1*np.eye(2))
            np.testing.assert_allclose(mp,mu,atol=2e-11,rtol=0)
            epp,predp=intervals(lp,ap,bp,test)
            row={"seed":seed,"residual_magnitude":magnitude,
                 "mean_prediction_change":float(np.max(np.abs(test@(mp-mu)))),
                 "noise_variance_change_percent":100*(bp/(ap-1)/(b/(a-1))-1)}
            for name,mask in (("target",target),("nontarget",~target)):
                row[name+"_prediction_width_change_percent"]=100*(np.mean(predp[mask])/np.mean(pred[mask])-1)
                row[name+"_epistemic_variance_change_percent"]=100*(np.mean(epp[mask])/np.mean(ep[mask])-1)
            rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUTPUT/"unknown_noise.csv",index=False)
    summary={str(magnitude):{
        metric:dict(zip(("q25","median","q75"),map(float,group[metric].quantile([.25,.5,.75]))))
        for metric in frame.columns if metric not in {"seed","residual_magnitude"}}
        for magnitude,group in frame.groupby("residual_magnitude")}
    (OUTPUT/"unknown_noise_summary.json").write_text(json.dumps({"checks":checks,"groups":summary},indent=2)+"\n")
    print(json.dumps({"checks":checks,"groups":summary},indent=2))


if __name__=="__main__":
    main()
