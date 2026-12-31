"""Study T, step 1: build the income task from the ACS 2018 one-year person files.

Task definition of Ding et al. (2021), "Retiring Adult": adults (AGEP > 16) with
PINCP > 100, WKHP > 0 and PWGTP >= 1; label = PINCP > 50000; ten features.

Usage: python -I code/prep_T.py data/raw/acs2018 data/acs_income
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for z in sorted(src.glob("csv_p*.zip")):
    st = z.stem[-2:]
    with zipfile.ZipFile(z) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(name) as fh:
            df = pd.read_csv(fh, usecols=FEATURES + ["PINCP", "PWGTP"], dtype=float)
    df = df[(df.AGEP > 16) & (df.PINCP > 100) & (df.WKHP > 0) & (df.PWGTP >= 1)]
    X = df[FEATURES].fillna(0).to_numpy(np.float32)
    y = (df.PINCP > 50000).to_numpy(np.int8)
    np.savez_compressed(dst / f"{st}.npz", X=X, y=y)
    print(st, len(y), round(float(y.mean()), 4), flush=True)
