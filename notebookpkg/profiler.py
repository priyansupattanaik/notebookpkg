import pandas as pd

def profile(path, drop_cols=None):
    """
    Read the CSV and return column type info.
    If drop_cols is provided, those columns are excluded before profiling.
    """
    df = pd.read_csv(path)

    # Drop unwanted columns before profiling
    if drop_cols:
        existing = [c for c in drop_cols if c in df.columns]
        missing  = [c for c in drop_cols if c not in df.columns]
        if missing:
            print(f"Warning: columns not found and skipped: {missing}")
        df = df.drop(columns=existing)

    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(exclude='number').columns.tolist()

    return {
        'path':     path,
        'cols':     df.columns.tolist(),
        'num_cols': num_cols,
        'cat_cols': cat_cols,
        'shape':    df.shape,
    }
