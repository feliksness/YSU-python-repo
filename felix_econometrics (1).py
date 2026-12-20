# %% 1. Libraries and data
# numpy՝ մատրիցային հաշվարկների համար (ռեգրեսիա, լոգարիթմ, արմատ)
import numpy as np
# pandas՝ տվյալները աղյուսակի (DataFrame) տեսքով պահելու և մշակելու համար
import pandas as pd
# scipy.stats՝ t, F, χ² բաշխումներից p-արժեքներ ստանալու համար
from scipy import stats
# matplotlib՝ գրաֆիկներ կառուցելու համար
import matplotlib.pyplot as plt

# աղյուսակները էկրանին տպելիս թույլ ենք տալիս լայն տող
pd.set_option("display.width", 200)
# ցույց ենք տալիս բոլոր սյունակները (առանց "..." կրճատման)
pd.set_option("display.max_columns", None)
# թվերը տպում ենք ստորակետից հետո 4 նիշով
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

# Աղբյուր՝ World Bank WDI, 2024: LE = SP.DYN.LE00.IN, GDPPC = NY.GDP.PCAP.CD, TFR = SP.DYN.TFRT.IN
# կարդում ենք CSV ֆայլը DataFrame-ի մեջ
df = pd.read_csv("Felix_data.csv")
# փոփոխականների անունները՝ Y (կախյալ), X1 և X2 (բացատրող)
Y, X1, X2 = "LE", "GDPPC", "TFR"
# n՝ դիտարկումների (երկրների) քանակը
n = len(df)
# տպում ենք դիտարկումների քանակը
print("Observations:", n)
# տպում ենք աղյուսակի առաջին 5 տողը՝ տվյալները ստուգելու համար
print(df.head())

# %% 2. Descriptive statistics (as in EViews)
# ֆունկցիա, որը մեկ սյունակի (s) համար հաշվում է EViews-ի նկարագրական վիճակագրությունը
def describe(s):
    # Jarque-Bera նորմալության թեստ (վերադարձնում է վիճակագրությունը և p-ն)
    jb = stats.jarque_bera(s)
    # արդյունքները հավաքում ենք pandas Series-ի մեջ
    return pd.Series({"Mean": s.mean(),                          # միջին
                      "Median": s.median(),                      # մեդիան
                      "Maximum": s.max(),                        # առավելագույն
                      "Minimum": s.min(),                        # նվազագույն
                      "Std. Dev.": s.std(ddof=1),                # ստանդարտ շեղում (n-1-ով)
                      "Skewness": stats.skew(s),                 # ասիմետրիա
                      "Kurtosis": stats.kurtosis(s, fisher=False),  # էքսցես (նորմալի համար = 3)
                      "Jarque-Bera": jb.statistic,               # JB վիճակագրություն
                      "Probability": jb.pvalue,                  # JB թեստի p-արժեք
                      "Obs": len(s)})                            # դիտարկումների քանակ

# ֆունկցիան կիրառում ենք Y, X1, X2-ի վրա և միավորում մեկ աղյուսակում
desc = pd.DataFrame({v: describe(df[v]) for v in [Y, X1, X2]})
# տպում ենք նկարագրական վիճակագրության աղյուսակը
print(desc)

# %% 3. Correlation matrix and significance of r
# Պիրսոնի կոռելյացիայի մատրիցը երեք փոփոխականների համար
corr = df[[Y, X1, X2]].corr()
# տպում ենք կոռելյացիոն մատրիցը
print(corr)
# անցնում ենք փոփոխականների յուրաքանչյուր զույգով
for a, b in [(Y, X1), (Y, X2), (X1, X2)]:
    # վերցնում ենք զույգի կոռելյացիայի գործակիցը
    r = corr.loc[a, b]
    # r-ի նշանակալիության t-վիճակագրություն՝ t = r·√((n−2)/(1−r²))
    t = r * np.sqrt((n - 2) / (1 - r**2))
    # երկկողմանի p-արժեք t-բաշխումից (n−2 ազատության աստիճան)
    p = 2 * stats.t.sf(abs(t), n - 2)
    # տպում ենք r-ը, t-ն և p-ն
    print(f"r({a},{b}) = {r:.4f}   t = {t:.3f}   p = {p:.4g}")

# %% 4. OLS with numpy (matrix formula b = (X'X)^-1 X'y)
# OLS (փոքրագույն քառակուսիների) ֆունկցիա․ y՝ կախյալ, X՝ բացատրողների ցուցակ, names՝ անունները
def ols(y, X, names):
    # y-ը դարձնում ենք numpy զանգված (float)
    y = np.asarray(y, float)
    # կառուցում ենք X մատրիցը՝ առաջին սյունակը 1-եր (ազատ անդամ C), հետո բացատրողները
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    # n՝ դիտարկումներ, k՝ գործակիցների քանակ (ներառյալ C)
    n, k = X.shape
    # (X'X)^-1 մատրիցը
    XtX_inv = np.linalg.inv(X.T @ X)
    # գործակիցները՝ b = (X'X)^-1 X'y
    b = XtX_inv @ X.T @ y
    # մնացորդներ՝ e = y − Xb
    e = y - X @ b
    # մնացորդների քառակուսիների գումար (SSR)
    ssr = e @ e
    # ընդհանուր քառակուսիների գումար (SST)
    sst = ((y - y.mean())**2).sum()
    # սխալի դիսպերսիայի գնահատական՝ s² = SSR/(n−k)
    s2 = ssr / (n - k)
    # գործակիցների ստանդարտ սխալներ՝ √diag(s²·(X'X)^-1)
    se = np.sqrt(np.diag(s2 * XtX_inv))
    # t-վիճակագրություններ՝ b/se
    t = b / se
    # t-թեստի երկկողմանի p-արժեքներ
    p = 2 * stats.t.sf(np.abs(t), n - k)
    # դետերմինացիայի գործակից՝ R² = 1 − SSR/SST
    r2 = 1 - ssr / sst
    # ճշգրտված R²
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    # Ֆիշերի F-վիճակագրություն մոդելի նշանակալիության համար
    F = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    # լոգարիթմական ճշմարտանմանություն (Log likelihood)
    ll = -n / 2 * (1 + np.log(2 * np.pi) + np.log(ssr / n))
    # վերադարձնում ենք բոլոր արդյունքները բառարանի (dict) տեսքով
    return dict(b=b, se=se, t=t, p=p, e=e, fitted=X @ b, X=X, n=n, k=k,
                R2=r2, adjR2=adj, F=F,
                pF=stats.f.sf(F, k - 1, n - k),           # F-թեստի p-արժեք
                SSR=ssr, SSE=sst - ssr,                    # մնացորդային և բացատրված գումարներ
                SER=np.sqrt(s2),                           # ռեգրեսիայի ստանդարտ սխալ
                LL=ll,
                AIC=-2*ll/n + 2*k/n,                       # Akaike չափանիշ
                SC=-2*ll/n + k*np.log(n)/n,                # Schwarz չափանիշ
                DW=np.sum(np.diff(e)**2) / ssr,            # Durbin-Watson վիճակագրություն
                XtX_inv=XtX_inv,
                names=["C"] + names)                       # գործակիցների անունները

# հաղորդագրություն, որ ֆունկցիան պատրաստ է
print("ols() function is ready: returns b, se, t, p, R2, adjR2, F, SSR, LL, AIC, SC, DW")

# ֆունկցիա, որը ols-ի արդյունքից կազմում է EViews-ի ձևի գործակիցների աղյուսակ
def coef_table(m):
    return pd.DataFrame({"Coefficient": m["b"],      # գործակից
                         "Std. Error": m["se"],      # ստանդարտ սխալ
                         "t-Statistic": m["t"],      # t-վիճակագրություն
                         "Prob.": m["p"]},           # p-արժեք
                        index=m["names"])            # տողերի անունները՝ C, X1, X2...

# %% 5. Curve Estimation: 6 models for Y-X1 and Y-X2 (as in SPSS)
# ֆունկցիա, որը y-ի և x-ի համար գնահատում է SPSS-ի 6 մոդելները
def curve_models(y, x):
    # x-ի մասշտաբ (օր․ 100000)՝ X² և X³ մեծ թվերից խուսափելու համար
    s = 10.0 ** np.floor(np.log10(x.max()))
    # մասշտաբավորված x
    xs = x / s
    # յուրաքանչյուր մոդելի համար՝ (կախյալ փոփոխական, բացատրողներ, աստիճան)
    spec = {
        "Linear":      (y,         [x],                 1),   # Y = b0 + b1X
        "Quadratic":   (y,         [xs, xs**2],         2),   # Y = b0 + b1X + b2X²
        "Cubic":       (y,         [xs, xs**2, xs**3],  3),   # Y = b0 + b1X + b2X² + b3X³
        "Power":       (np.log(y), [np.log(x)],         1),   # lnY = ln b0 + b1·lnX
        "Exponential": (np.log(y), [x],                 1),   # lnY = ln b0 + b1·X
        "Logarithmic": (y,         [np.log(x)],         1)}   # Y = b0 + b1·lnX
    # rows՝ ամփոփ աղյուսակի տողեր, fits՝ մոդելների ամբողջական արդյունքներ
    rows, fits = [], {}
    # անցնում ենք 6 մոդելներով
    for name, (dep, regs, p) in spec.items():
        # գնահատում ենք մոդելը OLS-ով
        m = ols(dep, regs, [f"b{i}" for i in range(1, p + 1)])
        # պատճենում ենք գործակիցները
        b = m["b"].copy()
        # քառակուսային և խորանարդ մոդելներում գործակիցները վերադարձնում ենք x-ի սկզբնական մասշտաբին
        if name in ("Quadratic", "Cubic"):
            b[1:] = b[1:] / s ** np.arange(1, p + 1)
        # Power և Exponential մոդելներում SPSS-ը ցույց է տալիս b0 = e^(ազատ անդամ)
        if name in ("Power", "Exponential"):
            b[0] = np.exp(b[0])
        # պահում ենք մոդելի ամբողջական արդյունքը
        fits[name] = m
        # ավելացնում ենք ամփոփ տող՝ անուն, կախյալի տեսակ, R², adj R², F, Sig.F, գործակիցներ, max p
        rows.append([name, "lnY" if name in ("Power", "Exponential") else "Y",
                     m["R2"], m["adjR2"], m["F"], m["pF"], *b, *[np.nan] * (3 - p),
                     m["p"][1:].max()])
    # սյունակների անունները
    cols = ["Model", "Dep", "R2", "AdjR2", "F", "Sig.F", "b0", "b1", "b2", "b3", "max p(b)"]
    # վերադարձնում ենք ամփոփ աղյուսակը և մոդելները
    return pd.DataFrame(rows, columns=cols).set_index("Model"), fits

# թվերը տպում ենք 6 նշանակալի թվանշանով
pd.set_option("display.float_format", lambda v: f"{v:.6g}")
# 6 մոդելներ Y-ի և X1-ի (GDPPC) համար
res1, fits1 = curve_models(df[Y], df[X1])
# 6 մոդելներ Y-ի և X2-ի (TFR) համար
res2, fits2 = curve_models(df[Y], df[X2])
# տպում ենք երկու դեպքի արդյունքները
for lab, xv, res in [("X1", X1, res1), ("X2", X2, res2)]:
    # Model Summary՝ R², F, նշանակալիություն
    print(f"--- Y = {Y},  {lab} = {xv}: model summary ---")
    print(res[["Dep", "R2", "AdjR2", "F", "Sig.F", "max p(b)"]])
    # Parameter Estimates՝ գործակիցներ
    print(f"--- Y = {Y},  {lab} = {xv}: parameter estimates ---")
    print(res[["b0", "b1", "b2", "b3"]])
    print()

# %% 6. Choosing the best model
# Կանոն՝ մոդելը և բոլոր գործակիցները նշանակալի են (p < 0.05), R²-ը ամենաբարձրն է կամ դրանից ≤ 0.02 պակաս,
# իսկ եթե Y-ով և lnY-ով մոդելները համարժեք են, ընտրվում է lnY-ով մոդելը (հանձնարարության պահանջ)
def best_model(res):
    # թողնում ենք միայն նշանակալի մոդելները
    ok = res[(res["Sig.F"] < 0.05) & (res["max p(b)"] < 0.05)]
    # դրանցից ամենաբարձր R²-ը
    top = ok["R2"].max()
    # մոդելներ, որոնց R²-ը ամենաբարձրից պակաս է ոչ ավել, քան 0.02-ով
    cand = ok[ok["R2"] >= top - 0.02]
    # դրանցից lnY կախյալով մոդելները
    ln = cand[cand["Dep"] == "lnY"]
    # եթե կա lnY մոդել, ընտրում ենք դրանցից լավագույնը, հակառակ դեպքում՝ ընդհանուր լավագույնը
    return (ln if len(ln) else cand)["R2"].idxmax()

# լավագույն մոդելները X1-ի և X2-ի համար
best1, best2 = best_model(res1), best_model(res2)
# տպում ենք ընտրված մոդելները և դրանց R²-ը
print("Best model for X1 (GDPPC):", best1, " R2 =", round(res1.loc[best1, "R2"], 4))
print("Best model for X2 (TFR):  ", best2, " R2 =", round(res2.loc[best2, "R2"], 4))
# տպում ենք գնահատված հավասարումները
b = res1.loc[best1]; print(f"  LE = {b.b0:.4f} * GDPPC^{b.b1:.4f}")
b = res2.loc[best2]; print(f"  LE = {b.b0:.4f} * exp({b.b1:.4f} * TFR)")

# %% 7. Charts: scatter plots and curve fits
# ստեղծում ենք 1 տող և 2 սյունակ ունեցող գրաֆիկների պատուհան
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
# X1-ի և X2-ի հավասարաչափ արժեքներ՝ կորը գծելու համար
xg1 = np.linspace(df[X1].min(), df[X1].max(), 300)
xg2 = np.linspace(df[X2].min(), df[X2].max(), 300)
# առաջին գրաֆիկ՝ LE-ի և GDPPC-ի տվյալների ամպ
ax[0].scatter(df[X1], df[Y], s=12, alpha=.6)
# աստիճանային կորը՝ LE = b0·GDPPC^b1
ax[0].plot(xg1, res1.loc["Power", "b0"] * xg1 ** res1.loc["Power", "b1"], "r", label="Power")
# առանցքների անուններ, վերնագիր և լեգենդ
ax[0].set(xlabel=X1, ylabel=Y, title="LE vs GDPPC"); ax[0].legend()
# երկրորդ գրաֆիկ՝ LE-ի և TFR-ի տվյալների ամպ
ax[1].scatter(df[X2], df[Y], s=12, alpha=.6)
# էքսպոնենցիալ կորը՝ LE = b0·e^(b1·TFR)
ax[1].plot(xg2, res2.loc["Exponential", "b0"] * np.exp(res2.loc["Exponential", "b1"] * xg2), "r", label="Exponential")
ax[1].set(xlabel=X2, ylabel=Y, title="LE vs TFR"); ax[1].legend()
# դասավորում ենք գրաֆիկները և պահպանում PNG ֆայլում
plt.tight_layout(); plt.savefig("fig_curves.png", dpi=150)
print("Saved fig_curves.png")

# %% 8. Multiple regression: ln(LE) = b0 + b1*ln(GDPPC) + b2*TFR
# թվերը տպում ենք 6 նիշով (ինչպես EViews-ում)
pd.set_option("display.float_format", lambda v: f"{v:.6f}")
# կախյալ փոփոխական՝ ln(LE) (երկու լավագույն մոդելում էլ կախյալը lnY է)
y = np.log(df[Y])
# բացատրողներ՝ ln(GDPPC) (աստիճանային մոդելից) և TFR (էքսպոնենցիալ մոդելից)
lnx1 = np.log(df[X1]); x2 = df[X2]
# գնահատում ենք բազմագործոն մոդելը
M = ols(y, [lnx1, x2], ["LOG(GDPPC)", "TFR"])
# տպում ենք վերնագիրը և գործակիցների աղյուսակը
print("Dependent Variable: LOG(LE)   Method: Least Squares   n =", M["n"])
print(coef_table(M))
# տպում ենք մոդելի ամփոփ ցուցանիշները
for k in ["R2", "adjR2", "SER", "SSR", "LL", "F", "pF", "AIC", "SC", "DW"]:
    print(f"{k:>6}: {M[k]:.6f}")

# %% 9. Normality of residuals: Jarque-Bera
# բազմագործոն մոդելի մնացորդները
e = M["e"]
# Jarque-Bera թեստ մնացորդների համար (H0՝ նորմալ բաշխում)
jb = stats.jarque_bera(e)
# տպում ենք մնացորդների միջինը, ասիմետրիան և էքսցեսը
print(f"Mean = {e.mean():.2e}  Skewness = {stats.skew(e):.4f}  Kurtosis = {stats.kurtosis(e, fisher=False):.4f}")
# տպում ենք JB վիճակագրությունը և p-ն
print(f"Jarque-Bera = {jb.statistic:.4f}   Probability = {jb.pvalue:.6f}")

# %% 10. Heteroskedasticity: Breusch-Pagan-Godfrey and White
# մնացորդների քառակուսիներ
e2 = e**2
# BPG օժանդակ ռեգրեսիա՝ e² = a0 + a1·ln(GDPPC) + a2·TFR
bp = ols(e2, [lnx1, x2], ["LOG(GDPPC)", "TFR"])
# LM վիճակագրություն՝ Obs*R²
LM = n * bp["R2"]
# տպում ենք F-ը, Obs*R²-ը և դրանց p-ները (χ² 2 ազատության աստիճանով)
print(f"BPG:   F = {bp['F']:.4f} (p = {bp['pF']:.4f})   Obs*R2 = {LM:.4f} (p = {stats.chi2.sf(LM, 2):.4f})")
# White օժանդակ ռեգրեսիա՝ ավելացնում ենք քառակուսիները և խաչաձև արտադրյալը
wh = ols(e2, [lnx1, lnx1**2, lnx1 * x2, x2, x2**2], ["l", "l2", "lx", "x", "x2"])
# White թեստի Obs*R²
LMw = n * wh["R2"]
# տպում ենք White թեստի արդյունքները (χ² 5 ազատության աստիճանով)
print(f"White: F = {wh['F']:.4f} (p = {wh['pF']:.4f})   Obs*R2 = {LMw:.4f} (p = {stats.chi2.sf(LMw, 5):.4f})")

# %% 11. Autocorrelation: Breusch-Godfrey LM (2 lags) and Durbin-Watson
# 1-ին և 2-րդ լագի մնացորդներ (սկզբի բացակայող արժեքները՝ 0, ինչպես EViews-ում)
e_l1 = np.r_[0, e[:-1]]; e_l2 = np.r_[0, 0, e[:-2]]
# BG օժանդակ ռեգրեսիա՝ e = a0 + a1·ln(GDPPC) + a2·TFR + ρ1·e(−1) + ρ2·e(−2)
bg = ols(e, [lnx1, x2, e_l1, e_l2], ["l", "x", "e1", "e2"])
# F-վիճակագրություն լագային մնացորդների համատեղ նշանակալիության համար
Fbg = (bg["R2"] / 2) / ((1 - bg["R2"]) / (n - 5))
# տպում ենք F-ը, Obs*R²-ը և դրանց p-ները
print(f"Breusch-Godfrey: F = {Fbg:.4f} (p = {stats.f.sf(Fbg, 2, n - 5):.4f})   "
      f"Obs*R2 = {n * bg['R2']:.4f} (p = {stats.chi2.sf(n * bg['R2'], 2):.4f})")
# տպում ենք Durbin-Watson վիճակագրությունը (≈ 2 նշանակում է՝ ավտոկոռելյացիա չկա)
print(f"Durbin-Watson d = {M['DW']:.4f}")

# %% 12. Multicollinearity: VIF
# օժանդակ ռեգրեսիա՝ ln(GDPPC)-ն TFR-ի վրա
aux = ols(lnx1, [x2], ["TFR"])
# VIF = 1/(1 − R²) (երկու բացատրողի դեպքում երկուսի VIF-երը հավասար են)
vif = 1 / (1 - aux["R2"])
# տպում ենք VIF-ը (< 10՝ բազմակոլինեարություն չկա)
print(f"Centered VIF (LOG(GDPPC)) = VIF (TFR) = {vif:.4f}")

# %% 13. Specification: Ramsey RESET (1 fitted term)
# օժանդակ (չսահմանափակված) մոդել՝ ավելացնում ենք մոդելային արժեքների քառակուսին (FITTED²)
U = ols(y, [lnx1, x2, M["fitted"]**2], ["l", "x", "fit2"])
# F-վիճակագրություն՝ SSR-ների համեմատությամբ
F_reset = (M["SSR"] - U["SSR"]) / (U["SSR"] / (n - 4))
# ճշմարտանմանության հարաբերության (LR) վիճակագրություն
LR = 2 * (U["LL"] - M["LL"])
# տպում ենք t-ն, F-ը, LR-ը և դրանց p-ները
print(f"RESET: t = {abs(U['t'][-1]):.4f}   F = {F_reset:.4f} (p = {stats.f.sf(F_reset, 1, n - 4):.4f})   "
      f"LR = {LR:.4f} (p = {stats.chi2.sf(LR, 1):.4f})")

# %% 14. Robust (White HC1) standard errors
# X մատրիցը և գործակիցների քանակը բազմագործոն մոդելից
X = M["X"]; k = M["k"]
# «միջուկ»՝ X'·diag(e²)·X
meat = X.T @ (X * (e**2)[:, None])
# կայուն կովարիացիոն մատրից՝ n/(n−k)·(X'X)^-1·X'diag(e²)X·(X'X)^-1
V = n / (n - k) * M["XtX_inv"] @ meat @ M["XtX_inv"]
# կայուն ստանդարտ սխալներ և t-վիճակագրություններ
se_r = np.sqrt(np.diag(V)); t_r = M["b"] / se_r
# տպում ենք գործակիցները կայուն SE-ով, t-ով և p-ով
print(pd.DataFrame({"Coef": M["b"], "Robust SE": se_r, "t": t_r,
                    "Prob.": 2 * stats.t.sf(abs(t_r), n - k)}, index=M["names"]))

# %% 15. Forecast and forecast quality
# կանխատեսված LE՝ LEF = exp(ln LE^) (վերադառնում ենք լոգարիթմից)
LEF = np.exp(M["fitted"])
# կանխատեսման սխալ՝ փաստացի − կանխատեսված
err = df[Y] - LEF
# RMSE՝ միջին քառակուսային սխալ, MAE՝ միջին բացարձակ սխալ
rmse = np.sqrt((err**2).mean()); mae = err.abs().mean()
# MAPE՝ միջին բացարձակ տոկոսային սխալ
mape = (err.abs() / df[Y]).mean() * 100
# Թեյլի անհամապատասխանության գործակից (0՝ կատարյալ կանխատեսում)
theil = rmse / (np.sqrt((LEF**2).mean()) + np.sqrt((df[Y]**2).mean()))
# միջին քառակուսային սխալ (MSE)՝ բաժանման համար
mse = (err**2).mean()
# կանխատեսման և փաստացի շարքերի ստանդարտ շեղումները և կոռելյացիան
sf, sa = LEF.std(ddof=0), df[Y].std(ddof=0); rho = np.corrcoef(LEF, df[Y])[0, 1]
# տպում ենք որակի ցուցանիշները
print(f"RMSE = {rmse:.4f}  MAE = {mae:.4f}  MAPE = {mape:.4f}%  Theil U = {theil:.4f}")
# սխալի բաժանումը՝ շեղման (Bias), դիսպերսիայի (Variance) և կովարիացիայի (Covariance) մասերի
print(f"Bias = {(LEF.mean() - df[Y].mean())**2 / mse:.4f}  Variance = {(sf - sa)**2 / mse:.4f}  "
      f"Covariance = {2 * (1 - rho) * sf * sa / mse:.4f}")

# Հայաստան՝ ՀՆԱ-ի 10% աճի սցենար
# վերցնում ենք Հայաստանի տողը
arm = df[df.iso3 == "ARM"].iloc[0]
# ֆունկցիա, որը տրված GDPPC-ի և TFR-ի համար հաշվում է LE-ի կանխատեսումը
pred = lambda g, t: np.exp(M["b"][0] + M["b"][1] * np.log(g) + M["b"][2] * t)
# տպում ենք փաստացի, մոդելային և սցենարային արժեքները
print(f"Armenia: actual LE = {arm.LE:.2f}, model = {pred(arm.GDPPC, arm.TFR):.2f}, "
      f"GDPPC +10% -> {pred(arm.GDPPC * 1.1, arm.TFR):.2f}")
