# %% 1. Libraries and data
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

# World Bank WDI, 2024: LE = SP.DYN.LE00.IN, GDPPC = NY.GDP.PCAP.CD, TFR = SP.DYN.TFRT.IN
df = pd.read_csv("Felix_data.csv")
Y, X1, X2 = "LE", "GDPPC", "TFR"
n = len(df)
print("Observations:", n)
print(df.head())

# %% 2. Descriptive statistics (as in EViews)
def describe(s):
    jb = stats.jarque_bera(s)
    return pd.Series({"Mean": s.mean(), "Median": s.median(), "Maximum": s.max(),
                      "Minimum": s.min(), "Std. Dev.": s.std(ddof=1),
                      "Skewness": stats.skew(s), "Kurtosis": stats.kurtosis(s, fisher=False),
                      "Jarque-Bera": jb.statistic, "Probability": jb.pvalue, "Obs": len(s)})

desc = pd.DataFrame({v: describe(df[v]) for v in [Y, X1, X2]})
print(desc)

# %% 3. Correlation matrix and significance of r
corr = df[[Y, X1, X2]].corr()
print(corr)
for a, b in [(Y, X1), (Y, X2), (X1, X2)]:
    r = corr.loc[a, b]
    t = r * np.sqrt((n - 2) / (1 - r**2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    print(f"r({a},{b}) = {r:.4f}   t = {t:.3f}   p = {p:.4g}")

# %% 4. OLS with numpy (matrix formula b = (X'X)^-1 X'y)
def ols(y, X, names):
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    ssr = e @ e
    sst = ((y - y.mean())**2).sum()
    s2 = ssr / (n - k)
    se = np.sqrt(np.diag(s2 * XtX_inv))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    r2 = 1 - ssr / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    F = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    ll = -n / 2 * (1 + np.log(2 * np.pi) + np.log(ssr / n))
    return dict(b=b, se=se, t=t, p=p, e=e, fitted=X @ b, X=X, n=n, k=k, R2=r2, adjR2=adj,
                F=F, pF=stats.f.sf(F, k - 1, n - k), SSR=ssr, SSE=sst - ssr, SER=np.sqrt(s2),
                LL=ll, AIC=-2*ll/n + 2*k/n, SC=-2*ll/n + k*np.log(n)/n,
                DW=np.sum(np.diff(e)**2) / ssr, XtX_inv=XtX_inv,
                names=["C"] + names)

print("ols() function is ready: returns b, se, t, p, R2, adjR2, F, SSR, LL, AIC, SC, DW")

def coef_table(m):
    return pd.DataFrame({"Coefficient": m["b"], "Std. Error": m["se"],
                         "t-Statistic": m["t"], "Prob.": m["p"]}, index=m["names"])

# %% 5. Curve Estimation: 6 models for Y-X1 and Y-X2 (as in SPSS)
def curve_models(y, x):
    s = 10.0 ** np.floor(np.log10(x.max()))          # scaling for numerical stability
    xs = x / s
    spec = {
        "Linear":      (y,         [x],                 1),
        "Quadratic":   (y,         [xs, xs**2],         2),
        "Cubic":       (y,         [xs, xs**2, xs**3],  3),
        "Power":       (np.log(y), [np.log(x)],         1),
        "Exponential": (np.log(y), [x],                 1),
        "Logarithmic": (y,         [np.log(x)],         1)}
    rows, fits = [], {}
    for name, (dep, regs, p) in spec.items():
        m = ols(dep, regs, [f"b{i}" for i in range(1, p + 1)])
        b = m["b"].copy()
        if name in ("Quadratic", "Cubic"):            # return coefficients to original scale
            b[1:] = b[1:] / s ** np.arange(1, p + 1)
        if name in ("Power", "Exponential"):
            b[0] = np.exp(b[0])                       # SPSS reports b0 = e^(constant)
        fits[name] = m
        rows.append([name, "lnY" if name in ("Power", "Exponential") else "Y",
                     m["R2"], m["adjR2"], m["F"], m["pF"], *b, *[np.nan] * (3 - p),
                     m["p"][1:].max()])
    cols = ["Model", "Dep", "R2", "AdjR2", "F", "Sig.F", "b0", "b1", "b2", "b3", "max p(b)"]
    return pd.DataFrame(rows, columns=cols).set_index("Model"), fits

pd.set_option("display.float_format", lambda v: f"{v:.6g}")
res1, fits1 = curve_models(df[Y], df[X1])
res2, fits2 = curve_models(df[Y], df[X2])
for lab, xv, res in [("X1", X1, res1), ("X2", X2, res2)]:
    print(f"--- Y = {Y},  {lab} = {xv}: model summary ---")
    print(res[["Dep", "R2", "AdjR2", "F", "Sig.F", "max p(b)"]])
    print(f"--- Y = {Y},  {lab} = {xv}: parameter estimates ---")
    print(res[["b0", "b1", "b2", "b3"]])
    print()

# %% 6. Choosing the best model
# Rule: model and all coefficients significant (p < 0.05); highest R2 or within 0.02 of it;
# if a Y-model and a lnY-model are both best, the lnY-model is chosen (assignment rule).
def best_model(res):
    ok = res[(res["Sig.F"] < 0.05) & (res["max p(b)"] < 0.05)]
    top = ok["R2"].max()
    cand = ok[ok["R2"] >= top - 0.02]
    ln = cand[cand["Dep"] == "lnY"]
    return (ln if len(ln) else cand)["R2"].idxmax()

best1, best2 = best_model(res1), best_model(res2)
print("Best model for X1 (GDPPC):", best1, " R2 =", round(res1.loc[best1, "R2"], 4))
print("Best model for X2 (TFR):  ", best2, " R2 =", round(res2.loc[best2, "R2"], 4))
b = res1.loc[best1]; print(f"  LE = {b.b0:.4f} * GDPPC^{b.b1:.4f}")
b = res2.loc[best2]; print(f"  LE = {b.b0:.4f} * exp({b.b1:.4f} * TFR)")

# %% 7. Charts: scatter plots and curve fits
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
xg1 = np.linspace(df[X1].min(), df[X1].max(), 300)
xg2 = np.linspace(df[X2].min(), df[X2].max(), 300)
ax[0].scatter(df[X1], df[Y], s=12, alpha=.6)
ax[0].plot(xg1, res1.loc["Power", "b0"] * xg1 ** res1.loc["Power", "b1"], "r", label="Power")
ax[0].set(xlabel=X1, ylabel=Y, title="LE vs GDPPC"); ax[0].legend()
ax[1].scatter(df[X2], df[Y], s=12, alpha=.6)
ax[1].plot(xg2, res2.loc["Exponential", "b0"] * np.exp(res2.loc["Exponential", "b1"] * xg2), "r", label="Exponential")
ax[1].set(xlabel=X2, ylabel=Y, title="LE vs TFR"); ax[1].legend()
plt.tight_layout(); plt.savefig("fig_curves.png", dpi=150)
print("Saved fig_curves.png")

# %% 8. Multiple regression: ln(LE) = b0 + b1*ln(GDPPC) + b2*TFR
pd.set_option("display.float_format", lambda v: f"{v:.6f}")
y = np.log(df[Y])
lnx1 = np.log(df[X1]); x2 = df[X2]
M = ols(y, [lnx1, x2], ["LOG(GDPPC)", "TFR"])
print("Dependent Variable: LOG(LE)   Method: Least Squares   n =", M["n"])
print(coef_table(M))
for k in ["R2", "adjR2", "SER", "SSR", "LL", "F", "pF", "AIC", "SC", "DW"]:
    print(f"{k:>6}: {M[k]:.6f}")

# %% 9. Normality of residuals: Jarque-Bera
e = M["e"]
jb = stats.jarque_bera(e)
print(f"Mean = {e.mean():.2e}  Skewness = {stats.skew(e):.4f}  Kurtosis = {stats.kurtosis(e, fisher=False):.4f}")
print(f"Jarque-Bera = {jb.statistic:.4f}   Probability = {jb.pvalue:.6f}")

# %% 10. Heteroskedasticity: Breusch-Pagan-Godfrey and White
e2 = e**2
bp = ols(e2, [lnx1, x2], ["LOG(GDPPC)", "TFR"])
LM = n * bp["R2"]
print(f"BPG:   F = {bp['F']:.4f} (p = {bp['pF']:.4f})   Obs*R2 = {LM:.4f} (p = {stats.chi2.sf(LM, 2):.4f})")
wh = ols(e2, [lnx1, lnx1**2, lnx1 * x2, x2, x2**2], ["l", "l2", "lx", "x", "x2"])
LMw = n * wh["R2"]
print(f"White: F = {wh['F']:.4f} (p = {wh['pF']:.4f})   Obs*R2 = {LMw:.4f} (p = {stats.chi2.sf(LMw, 5):.4f})")

# %% 11. Autocorrelation: Breusch-Godfrey LM (2 lags) and Durbin-Watson
e_l1 = np.r_[0, e[:-1]]; e_l2 = np.r_[0, 0, e[:-2]]
bg = ols(e, [lnx1, x2, e_l1, e_l2], ["l", "x", "e1", "e2"])
Fbg = (bg["R2"] / 2) / ((1 - bg["R2"]) / (n - 5))
print(f"Breusch-Godfrey: F = {Fbg:.4f} (p = {stats.f.sf(Fbg, 2, n - 5):.4f})   "
      f"Obs*R2 = {n * bg['R2']:.4f} (p = {stats.chi2.sf(n * bg['R2'], 2):.4f})")
print(f"Durbin-Watson d = {M['DW']:.4f}")

# %% 12. Multicollinearity: VIF
aux = ols(lnx1, [x2], ["TFR"])
vif = 1 / (1 - aux["R2"])
print(f"Centered VIF (LOG(GDPPC)) = VIF (TFR) = {vif:.4f}")

# %% 13. Specification: Ramsey RESET (1 fitted term)
U = ols(y, [lnx1, x2, M["fitted"]**2], ["l", "x", "fit2"])
F_reset = (M["SSR"] - U["SSR"]) / (U["SSR"] / (n - 4))
LR = 2 * (U["LL"] - M["LL"])
print(f"RESET: t = {abs(U['t'][-1]):.4f}   F = {F_reset:.4f} (p = {stats.f.sf(F_reset, 1, n - 4):.4f})   "
      f"LR = {LR:.4f} (p = {stats.chi2.sf(LR, 1):.4f})")

# %% 14. Robust (White HC1) standard errors
X = M["X"]; k = M["k"]
meat = X.T @ (X * (e**2)[:, None])
V = n / (n - k) * M["XtX_inv"] @ meat @ M["XtX_inv"]
se_r = np.sqrt(np.diag(V)); t_r = M["b"] / se_r
print(pd.DataFrame({"Coef": M["b"], "Robust SE": se_r, "t": t_r,
                    "Prob.": 2 * stats.t.sf(abs(t_r), n - k)}, index=M["names"]))

# %% 15. Forecast and forecast quality
LEF = np.exp(M["fitted"])
err = df[Y] - LEF
rmse = np.sqrt((err**2).mean()); mae = err.abs().mean()
mape = (err.abs() / df[Y]).mean() * 100
theil = rmse / (np.sqrt((LEF**2).mean()) + np.sqrt((df[Y]**2).mean()))
mse = (err**2).mean()
sf, sa = LEF.std(ddof=0), df[Y].std(ddof=0); rho = np.corrcoef(LEF, df[Y])[0, 1]
print(f"RMSE = {rmse:.4f}  MAE = {mae:.4f}  MAPE = {mape:.4f}%  Theil U = {theil:.4f}")
print(f"Bias = {(LEF.mean() - df[Y].mean())**2 / mse:.4f}  Variance = {(sf - sa)**2 / mse:.4f}  "
      f"Covariance = {2 * (1 - rho) * sf * sa / mse:.4f}")

# Armenia: GDP per capita +10%
arm = df[df.iso3 == "ARM"].iloc[0]
pred = lambda g, t: np.exp(M["b"][0] + M["b"][1] * np.log(g) + M["b"][2] * t)
print(f"Armenia: actual LE = {arm.LE:.2f}, model = {pred(arm.GDPPC, arm.TFR):.2f}, "
      f"GDPPC +10% -> {pred(arm.GDPPC * 1.1, arm.TFR):.2f}")
