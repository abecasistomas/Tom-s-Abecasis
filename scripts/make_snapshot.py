"""Optional: save a copy of the API data into data_snapshot/.

The app always tries the live APIs first (Yahoo Finance and FRED, exactly as the notebook).
If the server cannot reach them on the day (Yahoo sometimes rate-limits shared servers),
the app falls back to this snapshot and says so on screen.

Usage, from the repository root:  python scripts/make_snapshot.py
Then commit the data_snapshot/ folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fm import data  # noqa: E402

md = data.download_all()
data.save_snapshot(md)
print(f'Saved snapshot to {data.SNAPSHOT_DIR} ({md.df_prices.shape[1]} stocks, '
      f'{len(md.df_prices_daily)} daily rows, DHR factor {md.dhr_jump:.3f})')
