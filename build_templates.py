"""
Run this once to generate all template .ipynb files.
Usage: python build_templates.py
"""
import nbformat
import json
import os

BASE = os.path.join(os.path.dirname(__file__), 'notebookpkg', 'templates')

def make_code(source):
    return nbformat.v4.new_code_cell(source)

def make_md(source):
    return nbformat.v4.new_markdown_cell(source)

def save_nb(cells, path):
    nb = nbformat.v4.new_notebook(cells=cells)
    with open(path, 'w') as f:
        nbformat.write(nb, f)
    print(f"✓ {path}")

def save_meta(meta, path):
    with open(path, 'w') as f:
        json.dump(meta, f, indent=2)

# ──────────────────────────────────────────
# EDA BASIC
# ──────────────────────────────────────────
cells = [
    make_md("# EDA — Basic\nDataset: `{{DATASET_PATH}}`"),
    make_code("import pandas as pd\nimport numpy as np"),
    make_code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    make_code("df.shape"),
    make_code("df.info()"),
    make_code("df.describe()"),
    make_code("df.isnull().sum()"),
    make_code("df.dtypes"),
    make_code("df.nunique()"),
]
save_nb(cells, os.path.join(BASE, 'eda-basic', 'template.ipynb'))
save_meta({
    "name": "eda-basic",
    "description": "Basic EDA: shape, info, describe, nulls, dtypes",
    "needs_target": False
}, os.path.join(BASE, 'eda-basic', 'meta.json'))

# ──────────────────────────────────────────
# EDA VISUAL
# ──────────────────────────────────────────
cells = [
    make_md("# EDA — Visual\nDataset: `{{DATASET_PATH}}`"),
    make_code("import pandas as pd\nimport numpy as np\nimport seaborn as sns\nimport matplotlib.pyplot as plt"),
    make_code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    make_code("df.shape"),
    make_code("df.info()"),
    make_code("df.describe()"),
    make_code("df.isnull().sum()"),
    make_code("df.dtypes"),
    make_code("# Pairplot\nsns.pairplot(df)"),
    make_code("# Correlation heatmap\ncr = df.corr()\nsns.heatmap(cr, annot=True)\nplt.show()"),
    make_code(
        "# Distribution of numeric columns\n"
        "num_cols = {{NUMERIC_COLS}}\n"
        "for col in num_cols:\n"
        "    df[col].hist()\n"
        "    plt.title(col)\n"
        "    plt.show()"
    ),
]
save_nb(cells, os.path.join(BASE, 'eda-visual', 'template.ipynb'))
save_meta({
    "name": "eda-visual",
    "description": "Visual EDA: pairplot, heatmap, distributions",
    "needs_target": False
}, os.path.join(BASE, 'eda-visual', 'meta.json'))

# ──────────────────────────────────────────
# EDA FULL
# ──────────────────────────────────────────
cells = [
    make_md("# EDA — Full\nDataset: `{{DATASET_PATH}}`"),
    make_code("import pandas as pd\nimport numpy as np\nimport seaborn as sns\nimport matplotlib.pyplot as plt"),
    make_code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    make_code("df.shape"),
    make_code("df.info()"),
    make_code("df.describe()"),
    make_code("df.isnull().sum()"),
    make_code("df.dtypes"),
    make_code("# Pairplot\nsns.pairplot(df)"),
    make_code("# Correlation heatmap\ncr = df.corr()\nsns.heatmap(cr, annot=True)\nplt.show()"),
    make_code(
        "# Distribution of numeric columns\n"
        "num_cols = {{NUMERIC_COLS}}\n"
        "for col in num_cols:\n"
        "    df[col].hist()\n"
        "    plt.title(col)\n"
        "    plt.show()"
    ),
    make_code("# Skewness\ndf.skew()"),
    make_code(
        "# Outlier detection (IQR method)\n"
        "num_cols = {{NUMERIC_COLS}}\n"
        "for col in num_cols:\n"
        "    Q1 = df[col].quantile(0.25)\n"
        "    Q3 = df[col].quantile(0.75)\n"
        "    IQR = Q3 - Q1\n"
        "    out = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]\n"
        "    print(f'{col}: {len(out)} outliers')"
    ),
    make_code(
        "# Value counts for categorical columns\n"
        "cat_cols = {{CAT_COLS}}\n"
        "for col in cat_cols:\n"
        "    print(df[col].value_counts())\n"
        "    print()"
    ),
]
save_nb(cells, os.path.join(BASE, 'eda-full', 'template.ipynb'))
save_meta({
    "name": "eda-full",
    "description": "Full EDA: visual + outliers, skewness, value counts",
    "needs_target": False
}, os.path.join(BASE, 'eda-full', 'meta.json'))

# ──────────────────────────────────────────
# LINEAR REGRESSION  (CDAC Day 6 style)
# ──────────────────────────────────────────
cells = [
    make_md("# Linear Regression\nDataset: `{{DATASET_PATH}}`  |  Target: `{{TARGET_COL}}`"),
    make_code(
        "import pandas as pd\n"
        "import numpy as np\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.linear_model import LinearRegression\n"
        "import matplotlib.pyplot as plt\n"
        "import sklearn.metrics as metrics"
    ),
    make_code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    make_code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    make_code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)"),
    make_code("#Apply Linear Model\nlr = LinearRegression()\nlr.fit(X_train, y_train)"),
    make_code("#Make prediction\ny_p = lr.predict(X_test)\ny_p"),
    make_code(
        "#Visualize training data\n"
        "plt.scatter(X_train, y_train)\n"
        "plt.plot(X_train, lr.predict(X_train), color='red')\n"
        "plt.title('Training Data')\n"
        "plt.show()"
    ),
    make_code(
        "#Visualize testing data\n"
        "plt.scatter(X_test, y_test)\n"
        "plt.plot(X_train, lr.predict(X_train), color='red')\n"
        "plt.title('Testing Data')\n"
        "plt.show()"
    ),
    make_code("b = lr.coef_\nprint('Coefficient= ', b)"),
    make_code("a = lr.intercept_\nprint('Intercept= ', a)"),
    make_code("# MSE\nmetrics.mean_squared_error(y_test, y_p)"),
    make_code("# R-squared\nmetrics.r2_score(y_test, y_p)"),
]
save_nb(cells, os.path.join(BASE, 'linear-regression', 'template.ipynb'))
save_meta({
    "name": "linear-regression",
    "description": "Linear Regression: fit, predict, visualize, MSE, R²",
    "needs_target": True
}, os.path.join(BASE, 'linear-regression', 'meta.json'))

# ──────────────────────────────────────────
# POLYNOMIAL REGRESSION  (CDAC Day 6 style)
# ──────────────────────────────────────────
cells = [
    make_md("# Polynomial Regression (degree={{DEGREE}})\nDataset: `{{DATASET_PATH}}`  |  Target: `{{TARGET_COL}}`"),
    make_code(
        "import pandas as pd\n"
        "import numpy as np\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.linear_model import LinearRegression\n"
        "from sklearn.preprocessing import PolynomialFeatures\n"
        "import matplotlib.pyplot as plt\n"
        "import sklearn.metrics as metrics"
    ),
    make_code("df = pd.read_csv('{{DATASET_PATH}}')\ndf.head()"),
    make_code("X = df.iloc[:,:-1].values\ny = df.iloc[:,-1].values"),
    make_code("#Polynomial features\npoly = PolynomialFeatures(degree={{DEGREE}})\nX_p = poly.fit_transform(X)"),
    make_code("X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_p, y, test_size=0.2, random_state=0)"),
    make_code("#Apply Linear Model\nplr = LinearRegression()\nplr.fit(X_train_p, y_train_p)"),
    make_code("#Make prediction\ny_pred_p = plr.predict(X_test_p)\ny_pred_p"),
    make_code(
        "#Visualize (best for single-feature datasets)\n"
        "plt.scatter(X, y, color='blue')\n"
        "plt.plot(X_train_p, plr.predict(X_train_p), color='red')\n"
        "plt.title('Polynomial Regression')\n"
        "plt.show()"
    ),
    make_code("# MSE\nmetrics.mean_squared_error(y_test_p, y_pred_p)"),
    make_code("# R-squared\nmetrics.r2_score(y_test_p, y_pred_p)"),
]
save_nb(cells, os.path.join(BASE, 'polynomial-regression', 'template.ipynb'))
save_meta({
    "name": "polynomial-regression",
    "description": "Polynomial Regression: fit, predict, visualize, MSE, R²",
    "needs_target": True
}, os.path.join(BASE, 'polynomial-regression', 'meta.json'))

print("\nAll templates generated successfully!")
