# Dashboard (22 Nov 2026)

A static site in the same format as the LaNi₅ dashboard (`Hydrogen_Storage_TM_Mg/docs/HOW_TO_DEPLOY_DASHBOARD.md`).
Each page has one builder, which writes JSON into one template and produces `site/public/<page>.html`. Pages use React 18.3.1, htm 3.1.1 and 3Dmol 2.4.0.

| Page | Builder / template | Data |
|---|---|---|
| `/` overview | `build_index.py` / `index_page.html` | hand-kept lists in the builder |
| `/d1` | `build_d1.py` / `d1_page.html` | `06_d1_check/*`, `03_mace_descriptors/energy_drop.csv` |
| `/runs` | `build_runs.py` / `runs_page.html` | `05_md_size_energy/{energy_summary.csv, results, classes, traj}` |
| `/pressure` | `build_pressure.py` / `pressure_page.html` | `08_pressure_tests/{parts/*.csv, ref700.csv}` + snapshots read from the trajectories (about 3 min) |
| `/proposal` | `build_proposal.py` / `proposal_page.html` | hand-kept lists in the builder |
| `/zigzag` | `build_zigzag.py` / `zigzag_page.html` | `10_zigzag/{summary.csv, stability_c1.csv, intervals/, series/}` (run `10_zigzag/run_all.py` first) |

Shared: `common.py` (pack, build, extxyz reader), `common.css`, `common.js` (nav, theme, linked SVG charts, 3Dmol helpers).

    ~/anaconda3/envs/PEM/bin/python build_all.py
    cd site && cmd.exe /c "npx --yes wrangler@4 deploy"      # ask the user first; record the Version ID below

Access: enable Cloudflare Access on the Worker (see `site/wrangler.jsonc`). Check with
`curl -s -o /dev/null -w "%{http_code}\n" https://phasetrans-dashboard-202611.keeratikarn-pk.workers.dev/`: you want 302, not 200.

## Deploy log
- 2026-11-22 first deploy, Version ID 5f660747-a379-4ae8-b5e7-80ff303aa1a2 (pages /, /d1, /runs, /proposal). Access NOT yet enabled at deploy time (HTTP 200).
- 2026-11-27 deploy, Version ID 8015c2b7-0c96-475d-a8a8-cb3b0251391e (new pages /pressure, /movie, /movie-d; overview updated). Access still NOT enabled (HTTP 200); user asked to deploy anyway.
- 2026-12-03 deploy, Version ID 6338b105-c827-46dc-8180-77442fca1705 (new page /zigzag; overview and proposal tracker updated; nav link). Access still NOT enabled (HTTP 200); user asked to update the dashboard.
- 2026-12-03 deploy, Version ID 9378a497-638b-4c97-916f-c76d9c29a3ff (/zigzag: side-by-side MD movie + energy + barcode, conclusions; page 15.5 MB). Access still NOT enabled.
- 2026-12-03 18:20 deploy, Version ID bf41537f-e01f-4f48-b384-855c58a35012 (overview progress update: D3 chain, LANTA snapshot). Access still NOT enabled.
