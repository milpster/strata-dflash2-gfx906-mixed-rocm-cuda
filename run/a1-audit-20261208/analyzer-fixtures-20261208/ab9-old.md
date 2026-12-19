# ab9 results

git: `fixer/castagna-p1-p5-20261202 3602732612 Lent A/B driver: two legs per arm, runner md5 gate, box-state gate, DRY_RUN proof`

host: `7.3.8-x64v3-xanmod1`; nvidia: `NVIDIA GeForce RTX 3080 Laptop GPU, 7775 MiB, 8192 MiB`

| arm | ctx | engine | legs | PP med | spread | claims | rows | Σbegin_us | Σreply_us | Σd2h_us | Σlock_us | Σlock_spanned_us | Σqueue_us | Σksync_us | Σlaunch_us | Σupload_us | Σpack_us | serve_lines | wall_s | transfer_share | helper_side_us | rows/claim | fixed_cost/claim | gain | pipe_recovery | drift_vs_C | rxpci GB/s |
|---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---||---|

## TG sanity (cached rerun; walls = run1/run2 s)


Fresh-judge invariant (0 reused on every fresh leg): True
Confound flags (leg slices carrying 'below 512 MiB'): []

Σspans≈lock_us invariant (Σ8 prompt-claim sub-spans IS lock_us per the helper; violation tuple = arm, ctx, Σspans, Σlock_spanned): violations=none
