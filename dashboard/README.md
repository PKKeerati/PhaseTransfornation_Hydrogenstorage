# Dashboard (22 Nov 2026)

A static site in the same format as the LaNi₅ dashboard (`Hydrogen_Storage_TM_Mg/docs/HOW_TO_DEPLOY_DASHBOARD.md`).
Each page has one builder, which writes JSON into one template and produces `site/public/<page>.html`. Pages use React 18.3.1, htm 3.1.1 and 3Dmol 2.4.0.

| Page | Builder / template | Data |
|---|---|---|
| `/` overview | `build_index.py` / `index_page.html` | hand-kept lists in the builder |
| `/d1` | `build_d1.py` / `d1_page.html` | `06_d1_check/*`, `03_mace_descriptors/energy_drop.csv` |
| `/runs` | `build_runs.py` / `runs_page.html` | `05_md_size_energy/{energy_summary.csv, results, classes, traj}` |
| `/proposal` | `build_proposal.py` / `proposal_page.html` | hand-kept lists in the builder |

Shared: `common.py` (pack, build, extxyz reader), `common.css`, `common.js` (nav, theme, linked SVG charts, 3Dmol helpers).

    ~/anaconda3/envs/PEM/bin/python build_all.py
    cd site && cmd.exe /c "npx --yes wrangler@4 deploy"      # ask the user first; record the Version ID below

Access: enable Cloudflare Access on the Worker (see `site/wrangler.jsonc`). Check with
`curl -s -o /dev/null -w "%{http_code}\n" https://phasetrans-dashboard-202611.keeratikarn-pk.workers.dev/`: you want 302, not 200.

## Deploy log
- 2026-11-22 first deploy, Version ID 5f660747-a379-4ae8-b5e7-80ff303aa1a2 (pages /, /d1, /runs, /proposal). Access NOT yet enabled at deploy time (HTTP 200).
