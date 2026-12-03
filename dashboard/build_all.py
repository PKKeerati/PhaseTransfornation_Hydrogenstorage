"""Rebuild every dashboard page: python build_all.py  (env PEM: numpy, scipy)."""
import build_d1
import build_index
import build_movie
import build_pressure
import build_proposal
import build_runs
import build_zigzag

for m in (build_index, build_d1, build_runs, build_pressure, build_movie, build_proposal, build_zigzag):
    m.main()
