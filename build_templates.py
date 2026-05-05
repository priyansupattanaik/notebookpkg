"""
Run once to regenerate all 15 template .ipynb files.
Usage: python build_templates.py
"""
import nbformat, json, os

BASE = os.path.join(os.path.dirname(__file__), 'notebookpkg', 'templates')

def code(src): return nbformat.v4.new_code_cell(src)
def md(src):   return nbformat.v4.new_markdown_cell(src)

def save_nb(cells, path):
    nb = nbformat.v4.new_notebook(cells=cells)
    with open(path, 'w') as f: nbformat.write(nb, f)
    print(f"✓ {path}")

def save_meta(meta, path):
    with open(path, 'w') as f: json.dump(meta, f, indent=2)

def make_dir(name):
    os.makedirs(os.path.join(BASE, name), exist_ok=True)

# ─── 1. EDA-BASIC ────────────────────────────────────────────────────────────
make_dir('eda-basic')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.dtypes"),
    code("df.nunique()"),
], os.path.join(BASE, 'eda-basic', 'template.ipynb'))
save_meta({"name":"eda-basic","description":"Basic EDA: head, shape, info, describe, nulls, dtypes, nunique","needs_target":False}, os.path.join(BASE,'eda-basic','meta.json'))

# ─── 2. EDA-VISUAL ───────────────────────────────────────────────────────────
make_dir('eda-visual')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.dtypes"),
    code("sns.pairplot(df)"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)\nplt.show()"),
    code("# Distribution of numeric columns\nnum_cols = {{NUMERIC_COLS}}\nfor col in num_cols:\n    df[col].hist()\n    plt.title(col)\n    plt.show()"),
], os.path.join(BASE, 'eda-visual', 'template.ipynb'))
save_meta({"name":"eda-visual","description":"Visual EDA: pairplot, heatmap, distributions","needs_target":False}, os.path.join(BASE,'eda-visual','meta.json'))

# ─── 3. EDA-FULL ─────────────────────────────────────────────────────────────
make_dir('eda-full')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.dtypes"),
    code("df.duplicated().sum()"),
    code("sns.pairplot(df)"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)\nplt.show()"),
    code("# Distribution of numeric columns\nnum_cols = {{NUMERIC_COLS}}\nfor col in num_cols:\n    df[col].hist()\n    plt.title(col)\n    plt.show()"),
    code("# Boxplot to detect outliers\nnum_cols = {{NUMERIC_COLS}}\nfor col in num_cols:\n    sns.boxplot(x=df[col])\n    plt.title(col)\n    plt.show()"),
    code("# Skewness of numeric columns\ndf.skew(numeric_only=True)"),
    code("# Outlier detection (IQR method)\nnum_cols = {{NUMERIC_COLS}}\nfor col in num_cols:\n    Q1 = df[col].quantile(0.25)\n    Q3 = df[col].quantile(0.75)\n    IQR = Q3 - Q1\n    out = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]\n    print(f'{col}: {len(out)} outliers')"),
    code("# Value counts for categorical columns\ncat_cols = {{CAT_COLS}}\nfor col in cat_cols:\n    print(df[col].value_counts())\n    print()"),
], os.path.join(BASE, 'eda-full', 'template.ipynb'))
save_meta({"name":"eda-full","description":"Full EDA: visual + outliers, skewness, duplicates, value counts","needs_target":False}, os.path.join(BASE,'eda-full','meta.json'))

# ─── 4. LINEAR REGRESSION ────────────────────────────────────────────────────
make_dir('linear-regression')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn import metrics"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("sns.pairplot(df)"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)"),
    code("#Independent Variable\nX = df.iloc[:,:-1].values\n\n#Dependent Variable\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)"),
    code("#Apply Linear Model\nregressor = LinearRegression()\nregressor.fit(X_train, y_train)"),
    code("#Make prediction\ny_pred = regressor.predict(X_test)\ny_pred"),
    code("# Visualize training data\nplt.scatter(X_train, y_train) # Data points\nplt.plot(X_train, regressor.predict(X_train), color='red') #regression line\nplt.title('{{TARGET_COL}} vs Feature (Training set)')\nplt.xlabel('Feature')\nplt.ylabel('{{TARGET_COL}}')\nplt.show()"),
    code("# Visualize testing data\nplt.scatter(X_test, y_test) # Data points\nplt.plot(X_train, regressor.predict(X_train), color='red') #regression line\nplt.title('{{TARGET_COL}} vs Feature (Testing set)')\nplt.xlabel('Feature')\nplt.ylabel('{{TARGET_COL}}')\nplt.show()"),
    code("b = regressor.coef_\nprint(\"Coefficient= \", b)"),
    code("a = regressor.intercept_\nprint(\"Intercept= \", a)"),
    code("# MSE\nmetrics.mean_squared_error(y_test, y_pred)"),
    code("# R-squared\nmetrics.r2_score(y_test, y_pred)"),
], os.path.join(BASE, 'linear-regression', 'template.ipynb'))
save_meta({"name":"linear-regression","description":"Linear Regression: EDA, fit, predict, visualize, MSE, R²","needs_target":True}, os.path.join(BASE,'linear-regression','meta.json'))

# ─── 5. POLYNOMIAL REGRESSION ────────────────────────────────────────────────
make_dir('polynomial-regression')
save_nb([
    code("import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nimport seaborn as sns\nfrom sklearn.linear_model import LinearRegression\nimport matplotlib.pyplot as plt\nimport sklearn.metrics as metrics\nfrom sklearn.preprocessing import PolynomialFeatures"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.info()"),
    code("df.describe()"),
    code("sns.pairplot(df)"),
    code("cr = df.corr(numeric_only=True)\nsns.heatmap(cr, annot=True)"),
    code("X = df.iloc[:, :-1].values\ny = df.iloc[:, -1].values"),
    code("poly = PolynomialFeatures(degree={{DEGREE}})\nX_p = poly.fit_transform(X)\n\nX_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_p, y, test_size=0.2, random_state=0)"),
    code("plr = LinearRegression()\nplr.fit(X_train_p, y_train_p)"),
    code("# Smooth curve visualization\nX_gride = np.arange(X.min(), X.max(), 0.1)\nX_gride = X_gride.reshape((len(X_gride), 1))\nplt.scatter(X.flatten(), y, color='blue')\nplt.plot(X_gride, plr.predict(poly.transform(X_gride)), color='red')\nplt.title('Polynomial Regression (degree={{DEGREE}})')\nplt.show()"),
    code("y_pred_p = plr.predict(X_test_p)\ny_pred_p"),
    code("# MSE\nmetrics.mean_squared_error(y_test_p, y_pred_p)"),
    code("# R-squared\nmetrics.r2_score(y_test_p, y_pred_p)"),
], os.path.join(BASE, 'polynomial-regression', 'template.ipynb'))
save_meta({"name":"polynomial-regression","description":"Polynomial Regression: PolynomialFeatures, smooth curve plot, MSE, R²","needs_target":True}, os.path.join(BASE,'polynomial-regression','meta.json'))

# ─── 6. LOGISTIC REGRESSION ──────────────────────────────────────────────────
make_dir('logistic-regression')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)\nplt.show()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#Apply Logistic Regression Model\nlr = LogisticRegression()\nlr.fit(X_train, y_train)"),
    code("y_pred = lr.predict(X_test)\ny_pred"),
    code("# Accuracy\naccuracy_score(y_test, y_pred)"),
    code("# Confusion Matrix\ncm = confusion_matrix(y_test, y_pred)\nprint(cm)"),
    code("# Classification Report\nprint(classification_report(y_test, y_pred))"),
], os.path.join(BASE, 'logistic-regression', 'template.ipynb'))
save_meta({"name":"logistic-regression","description":"Logistic Regression: StandardScaler, fit, accuracy, confusion matrix, report","needs_target":True}, os.path.join(BASE,'logistic-regression','meta.json'))

# ─── 7. KNN CLASSIFIER ───────────────────────────────────────────────────────
make_dir('knn-classifier')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)\nplt.show()"),
    code("sns.pairplot(data=df)"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#KNN\nknn = KNeighborsClassifier()\nknn.fit(X_train, y_train)"),
    code("y_pred = knn.predict(X_test)\ny_pred"),
    code("# Accuracy\naccuracy_score(y_test, y_pred)"),
    code("# Confusion Matrix\ncm = confusion_matrix(y_test, y_pred)\nprint(cm)"),
    code("# Classification Report\nprint(classification_report(y_test, y_pred))"),
], os.path.join(BASE, 'knn-classifier', 'template.ipynb'))
save_meta({"name":"knn-classifier","description":"KNN Classifier: StandardScaler, fit, accuracy, confusion matrix, report","needs_target":True}, os.path.join(BASE,'knn-classifier','meta.json'))

# ─── 8. NAIVE BAYES ──────────────────────────────────────────────────────────
make_dir('naive-bayes')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("#heat map correlation\ncorr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True)\nplt.show()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)"),
    code("# StandardScaler — fit only on training data to prevent data leakage\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test  = sc.transform(X_test)"),
    code("#Naive Bayes\nnb = GaussianNB()\nnb.fit(X_train, y_train)"),
    code("y_pred = nb.predict(X_test)\ny_pred"),
    code("# Accuracy\naccuracy_score(y_test, y_pred)"),
    code("# Classification Report\nprint(classification_report(y_test, y_pred))"),
    code("# Confusion Matrix\ncm = confusion_matrix(y_test, y_pred)\nsns.heatmap(cm, annot=True, fmt='d')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.title('Confusion Matrix - Naive Bayes')\nplt.show()"),
], os.path.join(BASE, 'naive-bayes', 'template.ipynb'))
save_meta({"name":"naive-bayes","description":"Gaussian Naive Bayes: StandardScaler, fit, accuracy, confusion matrix heatmap","needs_target":True}, os.path.join(BASE,'naive-bayes','meta.json'))

# ─── 9. LASSO & RIDGE & ELASTICNET ─────────────────────────────────────────
make_dir('lasso-ridge')
save_nb([
    code("import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split, GridSearchCV\nimport seaborn as sns\nfrom sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet\nimport matplotlib.pyplot as plt\nimport sklearn.metrics as metrics\nfrom sklearn.preprocessing import StandardScaler"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.info()"),
    code("df.describe()"),
    code("df.columns"),
    code("df.shape"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#Apply Linear Model\nlm = LinearRegression()\nlm.fit(X_train, y_train)"),
    code("lm_coef = lm.coef_\nlm_coef1 = pd.Series(lm_coef, index=df.columns[:-1])\nlm_coef1"),
    code("plt.barh(y=lm_coef1.index, width=lm_coef1)\nplt.show()"),
    code("y_pred = lm.predict(X_test)\nmetrics.mean_squared_error(y_test, y_pred)"),
    code("#Lasso Algorithm\nlasso = Lasso(alpha=0.1)\nlasso.fit(X_train, y_train)"),
    code("y_pred_lasso = lasso.predict(X_test)\ny_pred_lasso"),
    code("mse_lasso = metrics.mean_squared_error(y_test, y_pred_lasso)\nmse_lasso"),
    code("r2 = metrics.r2_score(y_test, y_pred_lasso)\nr2"),
    code("coef = pd.Series(lasso.coef_, index=df.columns[:-1])\nplt.figure(figsize=(10,6))\ncoef.plot(kind='barh')\nplt.title('Lasso Coefficients')"),
    code("#Ridge Algorithm\nridge = Ridge(alpha=0.1)\nridge.fit(X_train, y_train)"),
    code("y_pred_ridge = ridge.predict(X_test)\ny_pred_ridge"),
    code("mse_ridge = metrics.mean_squared_error(y_test, y_pred_ridge)\nmse_ridge"),
    code("r2_ridge = metrics.r2_score(y_test, y_pred_ridge)\nr2_ridge"),
    code("coef_ridge = pd.Series(ridge.coef_, index=df.columns[:-1])\ncoef_ridge"),
    code("#ElasticNet Regression\nelastic = ElasticNet(alpha=0.1, l1_ratio=0.5)\nelastic.fit(X_train, y_train)"),
    code("y_pred_en = elastic.predict(X_test)\ny_pred_en"),
    code("mse_en = metrics.mean_squared_error(y_test, y_pred_en)\nmse_en"),
    code("r2_en = metrics.r2_score(y_test, y_pred_en)\nr2_en"),
    code("coef_en = pd.Series(elastic.coef_, index=df.columns[:-1])\nplt.figure(figsize=(10,6))\ncoef_en.plot(kind='barh')\nplt.title('ElasticNet Coefficients')"),
    code("# Hyperparameter Tuning: GridSearchCV\nlasso_grid = GridSearchCV(Lasso(), {'alpha': [0.001, 0.01, 0.1, 1, 10]}, scoring='r2', cv=5)\nlasso_grid.fit(X_train, y_train)\nprint('Best Lasso alpha:', lasso_grid.best_params_)"),
    code("ridge_grid = GridSearchCV(Ridge(), {'alpha': [0.001, 0.01, 0.1, 1, 10]}, scoring='r2', cv=5)\nridge_grid.fit(X_train, y_train)\nprint('Best Ridge alpha:', ridge_grid.best_params_)"),
    code("enet_grid = GridSearchCV(ElasticNet(), {'alpha': [0.001, 0.01, 0.1, 1, 10], 'l1_ratio': [0.2, 0.5, 0.7, 0.9]}, scoring='r2', cv=5)\nenet_grid.fit(X_train, y_train)\nprint('Best ElasticNet params:', enet_grid.best_params_)"),
], os.path.join(BASE, 'lasso-ridge', 'template.ipynb'))
save_meta({"name":"lasso-ridge","description":"Linear + Lasso + Ridge + ElasticNet with coefficient plots and GridSearchCV","needs_target":True}, os.path.join(BASE,'lasso-ridge','meta.json'))

# ─── 10. DECISION TREE ───────────────────────────────────────────────────────
make_dir('decision-tree')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn import tree\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("sns.histplot(df['{{TARGET_COL}}'], kde=True)\nplt.title('{{TARGET_COL}} Distribution')\nplt.show()"),
    code("sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')\nplt.title('Correlation Heatmap')\nplt.show()"),
    code("sns.pairplot(df, hue='{{TARGET_COL}}')"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("model = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=0)\nmodel.fit(X_train, y_train)"),
    code("y_pred_dt = model.predict(X_test)"),
    code("#Model Evaluation\naccuracy_score(y_test, y_pred_dt)"),
    code("confusion_matrix(y_test, y_pred_dt)"),
    code("print(classification_report(y_test, y_pred_dt))"),
    code("plt.figure(figsize=(20,10))\ntree.plot_tree(model, feature_names=df.columns[:-1].tolist(),\n               class_names=[str(c) for c in model.classes_], filled=True)\nplt.show()"),
], os.path.join(BASE, 'decision-tree', 'template.ipynb'))
save_meta({"name":"decision-tree","description":"Decision Tree: criterion=entropy, max_depth=5, plot_tree, accuracy, report","needs_target":True}, os.path.join(BASE,'decision-tree','meta.json'))

# ─── 11. RANDOM FOREST REGRESSOR ─────────────────────────────────────────────
make_dir('random-forest-regressor')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestRegressor\nfrom sklearn.metrics import mean_squared_error, r2_score"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("df.info()"),
    code("df.describe()"),
    code("#heat map correlation\ncorr = df.select_dtypes(include=['number']).corr()\nplt.figure(figsize=(10,7))\nsns.heatmap(corr, annot=True, cmap='coolwarm')"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    code("#Apply Model\nRFR = RandomForestRegressor(n_estimators=100, random_state=42)\nRFR.fit(X_train, y_train)"),
    code("y_pred = RFR.predict(X_test)\ny_pred"),
    code("mean_squared_error(y_test, y_pred)"),
    code("r2_score(y_test, y_pred)"),
    code("plt.scatter(y_test, y_pred)\nplt.xlabel('Actual Values')\nplt.ylabel('Predicted Values')\nplt.title('Actual vs Predicted — RFR')\nplt.show()"),
], os.path.join(BASE, 'random-forest-regressor', 'template.ipynb'))
save_meta({"name":"random-forest-regressor","description":"Random Forest Regressor: RFR, fit, MSE, R², Actual vs Predicted scatter","needs_target":True}, os.path.join(BASE,'random-forest-regressor','meta.json'))

# ─── 12. RANDOM FOREST CLASSIFIER ────────────────────────────────────────────
make_dir('random-forest-classifier')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("df.info()"),
    code("df.describe()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#Apply Model\nmodel1 = RandomForestClassifier(n_estimators=100, random_state=42)\nmodel1.fit(X_train, y_train)"),
    code("y_pred1 = model1.predict(X_test)"),
    code("accuracy_score(y_test, y_pred1)"),
    code("print(classification_report(y_test, y_pred1))"),
    code("cm = confusion_matrix(y_test, y_pred1)\nsns.heatmap(cm, annot=True)\nplt.title('Confusion Matrix')\nplt.xlabel('Predicted Labels')\nplt.ylabel('True Labels')\nplt.show()"),
    code("#Feature importance\nimp = model1.feature_importances_\nimp"),
    code("pd.Series(imp, index=df.columns[:-1]).plot(kind='bar')\nplt.title('Feature Importance')\nplt.xlabel('Feature')\nplt.show()"),
], os.path.join(BASE, 'random-forest-classifier', 'template.ipynb'))
save_meta({"name":"random-forest-classifier","description":"Random Forest Classifier: model1, accuracy, confusion matrix, feature importance","needs_target":True}, os.path.join(BASE,'random-forest-classifier','meta.json'))

# ─── 13. SVM CLASSIFIER ──────────────────────────────────────────────────────
make_dir('svm-classifier')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split, GridSearchCV\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df['{{TARGET_COL}}'].value_counts()"),
    code("sns.scatterplot(x=df.iloc[:,0], y=df.iloc[:,1], hue=df['{{TARGET_COL}}'])\nplt.title(f\"{df.columns[0]} vs {df.columns[1]} (Colored by {{TARGET_COL}}\")\nplt.xlabel(df.columns[0])\nplt.ylabel(df.columns[1])\nplt.show()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#Apply Model\nmodel = SVC(kernel='linear', random_state=0)\nmodel.fit(X_train, y_train)"),
    code("y_pred = model.predict(X_test)"),
    code("accuracy_score(y_test, y_pred)"),
    code("cm = confusion_matrix(y_test, y_pred)\ncm"),
    code("print(classification_report(y_test, y_pred))"),
    code("sns.heatmap(cm, annot=True, cmap='Blues')\nplt.title('Confusion Matrix — Linear SVM')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("# Decision boundary — Training Set (Linear SVM)\nx_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1\ny_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1\nh = 0.05\nxx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))\n\nZ = model.decision_function(np.c_[xx.ravel(), yy.ravel()])\nZ = Z.reshape(xx.shape)\n\nplt.figure(figsize=(8, 6))\nplt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)\nplt.colorbar(label='Decision Function Value')\n\nfor j in np.unique(y_train):\n    plt.scatter(X_train[y_train == j, 0], X_train[y_train == j, 1],\n                label='Class ' + str(j), edgecolors='k', s=20)\n\nplt.xlabel('Scaled Feature 1')\nplt.ylabel('Scaled Feature 2')\nplt.title('SVM Decision Boundary — Training Set (Linear)')\nplt.legend()\nplt.grid(True, linestyle='--', alpha=0.6)\nplt.show()"),
    code("# Decision boundary — Test Set (Linear SVM)\nx_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1\ny_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1\nh = 0.05\nxx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))\n\nZ = model.decision_function(np.c_[xx.ravel(), yy.ravel()])\nZ = Z.reshape(xx.shape)\n\nplt.figure(figsize=(8, 6))\nplt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)\nplt.colorbar(label='Decision Function Value')\n\nfor j in np.unique(y_test):\n    plt.scatter(X_test[y_test == j, 0], X_test[y_test == j, 1],\n                label='Class ' + str(j), edgecolors='k', s=20)\n\nplt.xlabel('Scaled Feature 1')\nplt.ylabel('Scaled Feature 2')\nplt.title('SVM Decision Boundary — Test Set (Linear)')\nplt.legend()\nplt.grid(True, linestyle='--', alpha=0.6)\nplt.show()"),
    code("# Feature Engineering: AgeSalary interaction term\ndf['AgeSalary'] = df.iloc[:,0] * df.iloc[:,1]\ndf.head()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)"),
    code("#Apply Model\nmodel1 = SVC(kernel='rbf', random_state=0)\nmodel1.fit(X_train, y_train)"),
    code("y_pred1 = model1.predict(X_test)"),
    code("accuracy_score(y_test, y_pred1)"),
    code("cm = confusion_matrix(y_test, y_pred1)\ncm"),
    code("print(classification_report(y_test, y_pred1))"),
    code("sns.heatmap(cm, annot=True, cmap='Greens')\nplt.title('Confusion Matrix — RBF SVM')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("# Decision boundary — RBF SVM (retrained on first 2 features for 2D plot)\nmodel_2d = SVC(kernel='rbf', random_state=0)\nmodel_2d.fit(X_train[:, :2], y_train)\n\nx_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1\ny_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1\nh = 0.05\nxx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))\n\nZ = model_2d.decision_function(np.c_[xx.ravel(), yy.ravel()])\nZ = Z.reshape(xx.shape)\n\nplt.figure(figsize=(8, 6))\nplt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)\nplt.colorbar(label='Decision Function Value')\n\nfor j in np.unique(y_train):\n    plt.scatter(X_train[y_train == j, 0], X_train[y_train == j, 1],\n                label='Class ' + str(j), edgecolors='k', s=20)\n\nplt.xlabel('Scaled Feature 1')\nplt.ylabel('Scaled Feature 2')\nplt.title('SVM Decision Boundary — Training Set (RBF)')\nplt.legend()\nplt.grid(True, linestyle='--', alpha=0.6)\nplt.show()"),
    code("# Hyperparameter Tuning: GridSearchCV\nparam_grid = {\n    'C': [0.1, 1, 10, 100],\n    'gamma': [1, 0.1, 0.01, 0.001],\n    'kernel': ['rbf']\n}\n\ngrid = GridSearchCV(estimator=SVC(), param_grid=param_grid, scoring='accuracy', cv=10, n_jobs=-1)\ngrid.fit(X_train, y_train)"),
    code("grid.best_params_"),
    code("grid.best_score_"),
    code("grid.best_estimator_"),
], os.path.join(BASE, 'svm-classifier', 'template.ipynb'))
save_meta({"name":"svm-classifier","description":"SVM: Linear + RBF kernel, decision boundaries, AgeSalary feature, GridSearchCV","needs_target":True}, os.path.join(BASE,'svm-classifier','meta.json'))

# ─── 14. KMEANS CLUSTERING ───────────────────────────────────────────────────
make_dir('kmeans-clustering')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.cluster import KMeans\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.metrics import silhouette_score"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("sns.pairplot(df)"),
    code("corr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True, cmap='viridis')"),
    code("sc = StandardScaler()\nX_sc = sc.fit_transform(df.select_dtypes(include='number'))"),
    code("#Elbow method\nintertia = []\n\nfor k in range(1, 10):\n    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)\n    kmeans.fit(X_sc)\n    intertia.append(kmeans.inertia_)"),
    code("plt.plot(range(1, 10), intertia, marker='*')\nplt.xlabel('Number of clusters')\nplt.ylabel('Inertia')\nplt.title('Elbow Method')\nplt.show()"),
    code("#Apply K means algorithm\nkmeans = KMeans(n_clusters={{N_CLUSTERS}}, random_state=0, n_init=10)\nkmeans.fit(X_sc)"),
    code("df['Cluster'] = kmeans.labels_\ndf.head()"),
    code("centers = kmeans.cluster_centers_\ncenter_original = sc.inverse_transform(centers)\n\nplt.scatter(X_sc[:,0], X_sc[:,1], c=df['Cluster'], cmap='viridis', s=50)\nplt.scatter(centers[:,0], centers[:,1], c='red', s=200, marker='*')\nplt.title('KMeans Clusters')\nplt.show()"),
    code("score = silhouette_score(X_sc, kmeans.labels_)\nprint('Silhouette Score:', score)"),
], os.path.join(BASE, 'kmeans-clustering', 'template.ipynb'))
save_meta({"name":"kmeans-clustering","description":"KMeans Clustering: StandardScaler, elbow method, silhouette score, cluster plot","needs_target":False}, os.path.join(BASE,'kmeans-clustering','meta.json'))

# ─── 15. MULTI MODEL COMPARE ─────────────────────────────────────────────────
make_dir('multi-model-compare')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.metrics import accuracy_score, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)"),
    code("#Logistic Regression\nmodel_lr = LogisticRegression()\nmodel_lr.fit(X_train, y_train)"),
    code("y_predlr = model_lr.predict(X_test)\ny_predlr"),
    code("accuracy_score(y_test, y_predlr)"),
    code("print(classification_report(y_test, y_predlr))"),
    code("#KNN\nmodel_knn = KNeighborsClassifier()\nmodel_knn.fit(X_train, y_train)"),
    code("y_pred_knn = model_knn.predict(X_test)\ny_pred_knn"),
    code("accuracy_score(y_test, y_pred_knn)"),
    code("print(classification_report(y_test, y_pred_knn))"),
    code("#Naive Bayes\nmodel_nb = GaussianNB()\nmodel_nb.fit(X_train, y_train)"),
    code("y_pred_nb = model_nb.predict(X_test)\ny_pred_nb"),
    code("accuracy_score(y_test, y_pred_nb)"),
    code("print(classification_report(y_test, y_pred_nb))"),
    code("# Model Comparison\nresults = {\n    'Logistic Regression': accuracy_score(y_test, y_predlr),\n    'KNN':                 accuracy_score(y_test, y_pred_knn),\n    'Naive Bayes':         accuracy_score(y_test, y_pred_nb)\n}\n\nfor model_name, acc in results.items():\n    print(f'{model_name}: {acc:.4f}')"),
], os.path.join(BASE, 'multi-model-compare', 'template.ipynb'))
save_meta({"name":"multi-model-compare","description":"LR + KNN + Naive Bayes on same dataset with accuracy comparison","needs_target":True}, os.path.join(BASE,'multi-model-compare','meta.json'))

# ─── 16. CROSS VALIDATION ────────────────────────────────────────────────────
make_dir('cross-validation')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import KFold\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.metrics import accuracy_score"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("sc = StandardScaler()\nX = sc.fit_transform(X)"),
    code("kf = KFold(n_splits=5, shuffle=True, random_state=42)"),
    code("model = LogisticRegression()"),
    code('scores = []\n\nfor train_index, val_index in kf.split(X):\n    x_train, x_val = X[train_index], X[val_index]\n    y_train, y_val = y[train_index], y[val_index]\n\n    model.fit(x_train, y_train)\n    y_pred = model.predict(x_val)\n\n    acc = accuracy_score(y_val, y_pred)\n    scores.append(acc)\n\n    print("Accuracys = ", scores)\n    print("Average accuracy = ", np.mean(scores))'),
], os.path.join(BASE, 'cross-validation', 'template.ipynb'))
save_meta({"name":"cross-validation","description":"KFold Cross Validation: 5-fold, LogisticRegression, per-fold accuracy and average","needs_target":True}, os.path.join(BASE,'cross-validation','meta.json'))

# ─── 17. DBSCAN CLUSTERING ───────────────────────────────────────────────────
make_dir('dbscan-clustering')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.cluster import DBSCAN, KMeans\nfrom sklearn.metrics import silhouette_score\nfrom sklearn.decomposition import PCA"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("corr = df.corr(numeric_only=True)\nplt.figure(figsize=(8, 6))\nsns.heatmap(corr, annot=True, cmap='coolwarm')\nplt.show()"),
    code("x = df.select_dtypes(include='number')\nsc = StandardScaler()\nx_sc = sc.fit_transform(x)"),
    code("#Kmeans\nkmeans = KMeans(n_clusters={{N_CLUSTERS}}, random_state=42)\ndf['kmean_cluster'] = kmeans.fit_predict(x_sc)\n\nkmeans_sc = silhouette_score(x_sc, df['kmean_cluster'])\nprint('KMeans Silhouette Score:', kmeans_sc)"),
    code("#apply dbscan\ndbscan = DBSCAN(eps=0.8, min_samples=5)\ndf['dbscan_cluster'] = dbscan.fit_predict(x_sc)"),
    code("db_labels = df['dbscan_cluster']\n#remove noise\nmask = db_labels != -1\nif len(set(db_labels[mask])) > 1:\n    dbscan_sc = silhouette_score(x_sc[mask], db_labels[mask])\nelse:\n    dbscan_sc = 'Not Valid Score'\nprint('DBSCAN Silhouette Score (excluding noise):', dbscan_sc)"),
    code("#Apply PCA\npca = PCA(n_components=2)\nx_pca = pca.fit_transform(x_sc)"),
    code("plt.figure(figsize=(15, 5))\n\nplt.subplot(1, 2, 1)\nfor cluster in set(df['kmean_cluster']):\n    mask_k = df['kmean_cluster'] == cluster\n    plt.scatter(x_pca[mask_k, 0], x_pca[mask_k, 1], label='Cluster ' + str(cluster), s=30)\nplt.legend()\nplt.title('KMeans')\n\nplt.subplot(1, 2, 2)\nfor cluster in set(df['dbscan_cluster']):\n    mask_d = df['dbscan_cluster'] == cluster\n    if cluster == -1:\n        plt.scatter(x_pca[mask_d, 0], x_pca[mask_d, 1], label='Noise', color='black', s=30)\n    else:\n        plt.scatter(x_pca[mask_d, 0], x_pca[mask_d, 1], label='Cluster ' + str(cluster), s=30)\nplt.legend()\nplt.title('DBSCAN')\n\nplt.tight_layout()\nplt.show()"),
], os.path.join(BASE, 'dbscan-clustering', 'template.ipynb'))
save_meta({"name":"dbscan-clustering","description":"DBSCAN vs KMeans clustering with PCA visualization and silhouette score","needs_target":False}, os.path.join(BASE,'dbscan-clustering','meta.json'))


# ─── 18. PCA ─────────────────────────────────────────────────────────────────
make_dir('pca')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.decomposition import PCA\nfrom sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("# Scatter plot of first two features before PCA\nplt.scatter(df.iloc[:,0], df.iloc[:,1], s=20)\nplt.title('Original Data')\nplt.xlabel(df.columns[0])\nplt.ylabel(df.columns[1])\nplt.show()"),
    code("sc = StandardScaler()\nX_sc = sc.fit_transform(df.select_dtypes(include='number'))\n\nprint('Scaled shape:', X_sc.shape)"),
    code("# Apply PCA\npca = PCA(n_components=2)\nX_pca = pca.fit_transform(X_sc)\n\nprint('PCA shape:', X_pca.shape)"),
    code("pca.explained_variance_ratio_"),
    code("print('PC1 variance:', round(pca.explained_variance_ratio_[0]*100, 2), '%')\nprint('PC2 variance:', round(pca.explained_variance_ratio_[1]*100, 2), '%')\nprint('Total variance:', round(pca.explained_variance_ratio_.sum()*100, 2), '%')"),
    code("X_pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])\nX_pca_df.head()"),
    code("plt.scatter(X_pca_df['PC1'], X_pca_df['PC2'], s=20)\nplt.title('PCA — 2 Principal Components')\nplt.xlabel('PC1')\nplt.ylabel('PC2')\nplt.show()"),
    code("# KMeans on PCA-reduced data\nwcss = []\nfor i in range(1, 11):\n    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)\n    kmeans.fit(X_pca)\n    wcss.append(kmeans.inertia_)\n\nplt.plot(range(1, 11), wcss, marker='o', linestyle='--')\nplt.title('Elbow Method for Optimal K')\nplt.xlabel('Number of Clusters (K)')\nplt.ylabel('WCSS')\nplt.show()"),
    code("kmeans = KMeans(n_clusters={{N_CLUSTERS}}, init='k-means++', max_iter=300, n_init=10, random_state=42)\nclusters = kmeans.fit_predict(X_pca)\nX_pca_df['cluster'] = clusters\nX_pca_df.head()"),
    code("for label in X_pca_df['cluster'].unique():\n    plt.scatter(\n        X_pca_df[X_pca_df['cluster'] == label]['PC1'],\n        X_pca_df[X_pca_df['cluster'] == label]['PC2'],\n        label='Cluster ' + str(label)\n    )\nplt.legend()\nplt.title('KMeans Clustering on PCA-Reduced Data')\nplt.xlabel('PC1')\nplt.ylabel('PC2')\nplt.show()"),
    code("silhouette_avg = silhouette_score(X_pca, clusters)\nprint('Silhouette Score:', round(silhouette_avg, 4))"),
], os.path.join(BASE, 'pca', 'template.ipynb'))
save_meta({"name":"pca","description":"PCA: StandardScaler, explained variance, 2D scatter, KMeans on PCA, silhouette score","needs_target":False}, os.path.join(BASE,'pca','meta.json'))

# ─── 19. ASSOCIATION RULES ───────────────────────────────────────────────────
make_dir('association-rules')
save_nb([
    code("# Install apyori if not already installed\n# !pip install apyori"),
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom apyori import apriori"),
    code("dataset = pd.read_csv('{{DATASET_PATH}}')\ndataset.head()"),
    code("dataset.info()"),
    code("dataset.shape"),
    code("dataset.isnull().sum()"),
    code("# Build transactions list — each row is one transaction\ntransactions = []\nfor i in range(0, len(dataset)):\n    transactions.append([str(dataset.values[i, j]) for j in range(0, dataset.shape[1])])\n\nprint('Total transactions:', len(transactions))\nprint('Sample transaction:', transactions[0][:5])"),
    code("# Apply Apriori algorithm\nrules = apriori(\n    transactions=transactions,\n    min_support=0.03,\n    min_confidence=0.2,\n    min_lift=1.25,\n    min_length=2\n)\n\nresults = list(rules)\nprint('Total rules found:', len(results))"),
    code("# Extract rules into readable DataFrame\ndef inspect(results):\n    lhs        = [tuple(result[2][0][0])[0] for result in results]\n    rhs        = [tuple(result[2][0][1])[0] for result in results]\n    support    = [result[1]                  for result in results]\n    confidence = [result[2][0][2]            for result in results]\n    lifts      = [result[2][0][3]            for result in results]\n    return list(zip(lhs, rhs, support, confidence, lifts))\n\nresultdf = pd.DataFrame(\n    inspect(results),\n    columns=['Left Hand Side', 'Right Hand Side', 'Support', 'Confidence', 'Lift']\n)\nresultdf"),
    code("# Top 10 rules by Lift\nresultdf.nlargest(n=10, columns='Lift')"),
], os.path.join(BASE, 'association-rules', 'template.ipynb'))
save_meta({"name":"association-rules","description":"Apriori: transactions from CSV, Support/Confidence/Lift, top rules by Lift","needs_target":False}, os.path.join(BASE,'association-rules','meta.json'))

# ─── 20. ARIMA FORECASTING ───────────────────────────────────────────────────
make_dir('arima-forecasting')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.metrics import mean_squared_error\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LinearRegression\nfrom statsmodels.tsa.stattools import adfuller\nfrom statsmodels.tsa.arima.model import ARIMA"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("# Parse date column and sort\ndf['{{TARGET_COL}}'] = pd.to_datetime(df['{{TARGET_COL}}'])\ndf = df.sort_values(by='{{TARGET_COL}}')\ndf.head()"),
    code("# Plot the time series\nsns.lineplot(x=df.columns[0], y=df.columns[1], data=df)\nplt.title('Time Series')\nplt.xlabel('Date')\nplt.ylabel(df.columns[1])\nplt.show()"),
    code("# Moving Average (window=12)\ndf['MA12'] = df.iloc[:,1].rolling(window=12).mean()\ndf[['MA12']].tail()"),
    code("# Plot original + moving average\nplt.plot(df.iloc[:,1].values, label='Original')\nplt.plot(df['MA12'].values, label='MA12', color='red')\nplt.title('Original vs Moving Average')\nplt.legend()\nplt.show()"),
    code("# ADF Test for stationarity\ndef adf_test(series):\n    result = adfuller(series.dropna())\n    print('ADF Statistic:', result[0])\n    print('p-value:', result[1])\n    if result[1] <= 0.05:\n        print('Result: Stationary')\n    else:\n        print('Result: Not Stationary')\n\nadf_test(df.iloc[:,1])"),
    code("# Make stationary using differencing if needed\ndf['diff'] = df.iloc[:,1].diff()\ndf.dropna(inplace=True)\n\nadf_test(df['diff'])"),
    code("# Train-Test Split for time series\nX = df.iloc[:,1].values\ntrain_size = int(len(X) * 0.7)\ntrain, test = X[:train_size], X[train_size:]\n\nprint('Train size:', len(train))\nprint('Test size:', len(test))"),
    code("# ARIMA — walk-forward prediction\nhistory = list(train)\nprediction = []\n\nfor t in range(len(test)):\n    model = ARIMA(history, order=(5, 1, 0))\n    model_fit = model.fit()\n    y_pred = model_fit.forecast()[0]\n    prediction.append(y_pred)\n    history.append(test[t])\n    print('Predicted =', round(y_pred, 2), ' Actual =', test[t])"),
    code("mse = mean_squared_error(test, prediction)\nprint('MSE =', mse)"),
    code("plt.plot(test, label='Actual')\nplt.plot(prediction, label='Predicted')\nplt.title('ARIMA — Actual vs Predicted')\nplt.legend()\nplt.show()"),
], os.path.join(BASE, 'arima-forecasting', 'template.ipynb'))
save_meta({"name":"arima-forecasting","description":"ARIMA time series: ADF stationarity test, differencing, walk-forward prediction, MSE","needs_target":True}, os.path.join(BASE,'arima-forecasting','meta.json'))

# ─── 21. TEXT CLASSIFICATION ─────────────────────────────────────────────────
make_dir('text-classification')
save_nb([
    code("import pandas as pd\nimport numpy as np\nfrom sklearn.feature_extraction.text import CountVectorizer\nfrom sklearn.naive_bayes import MultinomialNB\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix\nimport seaborn as sns\nimport matplotlib.pyplot as plt"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("df.shape"),
    code("df.info()"),
    code("df.isnull().sum()"),
    code("df['{{TARGET_COL}}'].value_counts()"),
    code("# Text column — adjust column name as needed\ntext_col = df.columns[0]\nlabel_col = '{{TARGET_COL}}'\n\nreviews = df[text_col].values\nlabels  = df[label_col].values\n\nprint('Text column :', text_col)\nprint('Label column:', label_col)\nprint('Total samples:', len(reviews))"),
    code("# Convert text to numerical features (Bag of Words)\nvectorizer = CountVectorizer()\nX = vectorizer.fit_transform(reviews)\n\nprint('Vocabulary size:', len(vectorizer.vocabulary_))\nprint('Feature matrix shape:', X.shape)"),
    code("y = labels\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)"),
    code("#Apply Algorithm\nmodel = MultinomialNB()\nmodel.fit(X_train, y_train)"),
    code("y_pred = model.predict(X_test)\ny_pred"),
    code("# Accuracy\naccuracy_score(y_test, y_pred)"),
    code("# Classification Report\nprint(classification_report(y_test, y_pred))"),
    code("# Confusion Matrix\ncm = confusion_matrix(y_test, y_pred)\nsns.heatmap(cm, annot=True, fmt='d', cmap='Blues')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.title('Confusion Matrix - MultinomialNB')\nplt.show()"),
], os.path.join(BASE, 'text-classification', 'template.ipynb'))
save_meta({"name":"text-classification","description":"Text Classification: CountVectorizer (Bag of Words) + MultinomialNB, accuracy, confusion matrix","needs_target":True}, os.path.join(BASE,'text-classification','meta.json'))

# ─── 22. ENSEMBLE METHODS ────────────────────────────────────────────────────
make_dir('ensemble-methods')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, StackingClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    code("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test  = sc.transform(X_test)"),
    code("# 1. Random Forest Classifier\nRFC = RandomForestClassifier(n_estimators=100, random_state=42)\nRFC.fit(X_train, y_train)"),
    code("y_pred_rfc = RFC.predict(X_test)"),
    code("accuracy_score(y_test, y_pred_rfc)"),
    code("print(classification_report(y_test, y_pred_rfc))"),
    code("cm_rfc = confusion_matrix(y_test, y_pred_rfc)\nsns.heatmap(cm_rfc, annot=True, cmap='Blues')\nplt.title('Confusion Matrix — Random Forest')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("#Feature importance\nimp = RFC.feature_importances_\npd.Series(imp, index=df.columns[:-1]).plot(kind='bar')\nplt.title('Feature Importance — Random Forest')\nplt.xlabel('Feature')\nplt.show()"),
    code("# 2. Bagging Classifier\nmodel_bag = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)\nmodel_bag.fit(X_train, y_train)"),
    code("y_pred_bag = model_bag.predict(X_test)"),
    code("accuracy_score(y_test, y_pred_bag)"),
    code("print(classification_report(y_test, y_pred_bag))"),
    code("cm_bag = confusion_matrix(y_test, y_pred_bag)\nsns.heatmap(cm_bag, annot=True, cmap='Greens')\nplt.title('Confusion Matrix — Bagging')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("# 3. AdaBoost Classifier\nmodel_ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)\nmodel_ada.fit(X_train, y_train)"),
    code("y_pred_ada = model_ada.predict(X_test)"),
    code("accuracy_score(y_test, y_pred_ada)"),
    code("print(classification_report(y_test, y_pred_ada))"),
    code("cm_ada = confusion_matrix(y_test, y_pred_ada)\nsns.heatmap(cm_ada, annot=True, cmap='Oranges')\nplt.title('Confusion Matrix — AdaBoost')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("feat_imp_ada = model_ada.feature_importances_\nplt.barh(df.columns[:-1].tolist(), feat_imp_ada)\nplt.xlabel('Importance')\nplt.ylabel('Features')\nplt.title('AdaBoost Feature Importance')\nplt.show()"),
    code("# 4. Stacking Classifier\nbase_model = [\n    ('dt',  DecisionTreeClassifier()),\n    ('svm', SVC())\n]\nmeta_model = LogisticRegression()\n\nmodel_stack = StackingClassifier(estimators=base_model, final_estimator=meta_model)\nmodel_stack.fit(X_train, y_train)"),
    code("y_pred_stack = model_stack.predict(X_test)"),
    code("accuracy_score(y_test, y_pred_stack)"),
    code("print(classification_report(y_test, y_pred_stack))"),
    code("cm_stack = confusion_matrix(y_test, y_pred_stack)\nsns.heatmap(cm_stack, annot=True, cmap='Purples')\nplt.title('Confusion Matrix — Stacking')\nplt.xlabel('Predicted')\nplt.ylabel('Actual')\nplt.show()"),
    code("# Model Accuracy Comparison\nresults = {\n    'Random Forest': accuracy_score(y_test, y_pred_rfc),\n    'Bagging':       accuracy_score(y_test, y_pred_bag),\n    'AdaBoost':      accuracy_score(y_test, y_pred_ada),\n    'Stacking':      accuracy_score(y_test, y_pred_stack),\n}\n\ncomparison = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])\ncomparison.plot(kind='bar', x='Model', y='Accuracy', color='steelblue', edgecolor='black', legend=False)\nplt.title('Model Accuracy Comparison')\nplt.ylabel('Accuracy')\nplt.xticks(rotation=0)\nplt.ylim(0, 1.05)\nplt.show()\n\nprint(comparison.to_string(index=False))"),
], os.path.join(BASE, 'ensemble-methods', 'template.ipynb'))
save_meta({"name":"ensemble-methods","description":"Random Forest + Bagging + AdaBoost + Stacking with accuracy comparison bar chart","needs_target":True}, os.path.join(BASE,'ensemble-methods','meta.json'))

# ─── 23. HIERARCHICAL CLUSTERING ─────────────────────────────────────────────
make_dir('hierarchical-clustering')
save_nb([
    code("import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.cluster import AgglomerativeClustering\nfrom sklearn.metrics import silhouette_score\nfrom scipy.cluster.hierarchy import dendrogram, linkage"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("df.duplicated().sum()"),
    code("sns.pairplot(df)"),
    code("corr = df.corr(numeric_only=True)\nsns.heatmap(corr, annot=True, cmap='viridis')\nplt.show()"),
    code("sc = StandardScaler()\nX_sc = sc.fit_transform(df.select_dtypes(include='number'))"),
    code("#Apply Model — Dendrogram\nmodel = linkage(X_sc, method='ward')\n\nplt.figure(figsize=(12, 5))\ndendrogram(model)\nplt.title('Dendrogram')\nplt.xlabel('Samples')\nplt.ylabel('Euclidean Distance')\nplt.show()"),
    code("#apply agglomerative clustering\nagg = AgglomerativeClustering(n_clusters={{N_CLUSTERS}})\nagg.fit(X_sc)\ndf['clusters'] = agg.labels_\ndf.head()"),
    code("# Cluster distribution\ndf['clusters'].value_counts()"),
    code("# Silhouette Score\nscore = silhouette_score(X_sc, agg.labels_)\nprint('Silhouette Score:', round(score, 4))"),
    code("# Visualize clusters (first 2 features)\nplt.scatter(X_sc[:,0], X_sc[:,1], c=df['clusters'], cmap='viridis', s=50)\nplt.title('Hierarchical Clustering — Agglomerative')\nplt.xlabel('Feature 1 (scaled)')\nplt.ylabel('Feature 2 (scaled)')\nplt.colorbar(label='Cluster')\nplt.show()"),
], os.path.join(BASE, 'hierarchical-clustering', 'template.ipynb'))
save_meta({"name":"hierarchical-clustering","description":"Hierarchical Clustering: linkage, dendrogram, AgglomerativeClustering, silhouette score","needs_target":False}, os.path.join(BASE,'hierarchical-clustering','meta.json'))

# ─── 24. MOVING AVERAGE ──────────────────────────────────────────────────────
make_dir('moving-average')
save_nb([
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns"),
    code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    code("{{DROP_CODE}}"),
    code("df.shape"),
    code("df.info()"),
    code("df.describe()"),
    code("df.isnull().sum()"),
    code("# Simple Moving Average (window = 3)\n# Rolling — takes a moving window over data and applies calculation\n# window — size of group\ndf['MA'] = df['{{TARGET_COL}}'].rolling(window=3).mean()\ndf"),
    code("# Plot original vs moving average\nplt.plot(df['{{TARGET_COL}}'].values, label='Original', marker='o')\nplt.plot(df['MA'].values, label='MA (window=3)', color='red')\nplt.title('Simple Moving Average')\nplt.xlabel('Time')\nplt.ylabel('{{TARGET_COL}}')\nplt.legend()\nplt.show()"),
    code("# Weighted Moving Average\nwindow = df['{{TARGET_COL}}'].tail(3).values\nprint('Window:', window)\n\n# Weights — more recent values get higher weight\nweight = np.arange(1, len(window)+1)\nprint('Weights:', weight)\n\n# Normalize weights\nWA = weight / weight.sum()\nprint('Normalized weights:', WA)\n\n# Forecast next value\nforecast = np.sum(window * WA)\nprint('WMA Forecast (next value):', round(forecast, 2))"),
    code("# Exponential Moving Average\nalpha = 0.4\nexp_smooth = [df['{{TARGET_COL}}'].iloc[0]]\n\nfor val in df['{{TARGET_COL}}'].iloc[1:]:\n    exp_smooth.append(alpha * val + (1 - alpha) * exp_smooth[-1])\n\ndf['EMA'] = exp_smooth\ndf"),
    code("# Plot all three\nplt.plot(df['{{TARGET_COL}}'].values, label='Original', marker='o')\nplt.plot(df['MA'].values, label='SMA (window=3)', color='red')\nplt.plot(df['EMA'].values, label='EMA (alpha=0.4)', color='green')\nplt.title('SMA vs EMA')\nplt.xlabel('Time')\nplt.ylabel('{{TARGET_COL}}')\nplt.legend()\nplt.show()"),
    code("print('Simple Moving Average (last 3):')\nprint(df['MA'].dropna().values)\nprint()\nprint('WMA Forecast (next value):', round(forecast, 2))\nprint()\nprint('Exponential Moving Average:')\nprint(df['EMA'].round(2).values)"),
], os.path.join(BASE, 'moving-average', 'template.ipynb'))
save_meta({"name":"moving-average","description":"Moving Average: Simple (rolling), Weighted MA with forecast, Exponential MA","needs_target":True}, os.path.join(BASE,'moving-average','meta.json'))

print("\n✅ All 25 templates generated successfully!")

