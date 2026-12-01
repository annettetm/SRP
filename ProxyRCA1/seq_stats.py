import sys, glob, pandas as pd
files = sys.argv[1:] or glob.glob("ProxyRCA*/data/*/df_rows.pkl")
for f in files:
    df = pd.read_pickle(f)
    L = df.groupby("uindex").size()
    print(f"\n{f}")
    print(f"  users={L.size:,}  items={df['iindex'].nunique():,}  interactions={len(df):,}")
    print(f"  avg={L.mean():.2f}  median={L.median():.0f}  min={L.min()}  max={L.max()}")
    print(f"  p90={L.quantile(0.9):.0f}  p95={L.quantile(0.95):.0f}  p99={L.quantile(0.99):.0f}")
