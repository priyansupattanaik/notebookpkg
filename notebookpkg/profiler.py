import pandas as pd

def profile(path):
    df = pd.read_csv(path)
    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(exclude='number').columns.tolist()
    return {
        'path': path,
        'cols': df.columns.tolist(),
        'num_cols': num_cols,
        'cat_cols': cat_cols,
        'shape': df.shape
    }
