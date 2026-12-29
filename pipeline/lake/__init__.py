import warnings as _w

# pandas 2.3 × numpy: even pd.Timedelta("1h") raises this; library-level, not our code
_w.filterwarnings("ignore", message="The 'generic' unit for NumPy timedelta is deprecated", category=DeprecationWarning)
