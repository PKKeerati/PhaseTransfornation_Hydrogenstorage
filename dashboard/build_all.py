"""Rebuild every dashboard page: python build_all.py  (env PEM: numpy, scipy)."""
import build_d1
import build_index
import build_proposal
import build_runs

for m in (build_index, build_d1, build_runs, build_proposal):
    m.main()
