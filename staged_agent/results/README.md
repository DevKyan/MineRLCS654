# staged_agent/results

**In this repository:** `final210.csv` (entry G, seeds 800–1009) and `final210_dqfd.csv` (DQfD final 210,
same seeds). Report: `python scripts/final210_report.py results/final210.csv` from `staged_agent/`.
**Kept privately** (with the experiment scripts and comparison arms that produced them; their sha256 are
listed below): `cmp600_v3.csv`, `relax600_bc_k3.csv`, `relax600_ppo_k3.csv`, all chunk CSVs and the smoke CSVs.

Chunks a-d (cmp600_v3, relax600_bc_k3, relax600_ppo_k3) and a-g (final210, final210_dqfd) merged; pre-registered docs still name the chunks. Each run's result CSV is `<prefix>.csv`. The chunks it was run in (`<prefix>_a.csv`, `<prefix>_b.csv`, ...)
were merged: the header once, then the chunks' rows in order, bytes unchanged. Chunk names, sha256 and
row counts are in the [Merge manifest](#merge-manifest) section below. The chunk files are no longer in git (see
`.gitignore`) but stay on disk where they were produced.

Pre-registered docs (COMPARE_PLAN.md and NOTES_IRON.md, the lab notebook: see `docs/PREREGISTRATION.md`;
`staged_agent/RESULTS.md` (kept privately), `docs/RESULTS.md`) and the queue scripts (kept privately) still name the chunks; they were not edited. Report scripts give
the same results on `<prefix>.csv` as on its chunk list (checked 2026-12-06), except
`scripts/compare_paired.py` (kept privately): it reads stall counts from `logs/<csv name>.log`, and the job logs are per chunk.

## Merge manifest

Chunked result CSVs `<prefix>_<letter>.csv` in this directory were merged into one `<prefix>.csv`:
the header line once, then each chunk's data lines in chunk order (a, b, c, ...), bytes unchanged.
The chunk files are no longer tracked in git (listed in `.gitignore`); they remain on disk
and are identified below by sha256. Merged 2026-12-06.

### `cmp600_v3.csv` (kept privately)

100 rows, sha256 `19d781559854999e15d194d34afc44e494c4318a9d46df4a779ae30089917619`

| chunk | rows | sha256 |
|---|---|---|
| `cmp600_v3_a.csv` | 25 | `b29d6e15c681b1e7aa8aac7a699690e2d6ece1d786309307a3ef7fc309d47d29` |
| `cmp600_v3_b.csv` | 25 | `e17b7c68d3a67bfedb4288f1f34f57ad41850f60a2891a46473c92365683e64a` |
| `cmp600_v3_c.csv` | 25 | `7dfd5d867cd150e8463022b181da7ed473bbfe6032aa77afe6660576602c431c` |
| `cmp600_v3_d.csv` | 25 | `62e348c60e56712ff863e160b55e5b53c63b7df3ea06dfc67ace8477261ba18f` |

### `final210.csv` (already tracked before the merge; its bytes equal the merge of the chunks, so it was left unchanged)

210 rows, sha256 `bf31a8c15575561aadcf760f79145b74797dace2c1e5c4ad8b3c70a0546d371d`

| chunk | rows | sha256 |
|---|---|---|
| `final210_a.csv` | 30 | `d40153bfdf5eb8b69e2ecd47843f74140caf539ed8bb7a5811c752110411c50d` |
| `final210_b.csv` | 30 | `c32f3586d69676f399cb5833adb9b943f9ec7580b7d81055906551d643d46654` |
| `final210_c.csv` | 30 | `8cfa90771ffc46e4feb3f2214b7ac9cbe78651931ae87ad1e87a0bd1a8650d7d` |
| `final210_d.csv` | 30 | `cc661c99fe0253e01b536771fd558ad5cfe83db4a81a8bae54c0d7389caca6bb` |
| `final210_e.csv` | 30 | `98c44282e1a040a2d69bfa22af576304fbca973921e295637cf10314c1d913b4` |
| `final210_f.csv` | 30 | `68b9e2e8baabf45860225fb366896651559ac470bb0e4e147f5aed3560cec5fa` |
| `final210_g.csv` | 30 | `0a3576616944684d7f39df51c592760a083a98abca5a3d4818c948779f2aaddd` |

### `final210_dqfd.csv`

210 rows, sha256 `0abc08aecc48c98b6027133fb3b0e1d1225f704398dd5f3e2d5d59f690ae845a`

| chunk | rows | sha256 |
|---|---|---|
| `final210_dqfd_a.csv` | 30 | `56bc0472eee166afdede0b110f20f5b197328374582a7658026296b2ebef0d26` |
| `final210_dqfd_b.csv` | 30 | `c57b78f2a0ec9b3c2d0dc8afeabcdd321548f8a2abdcc2dec429929ea6b05a83` |
| `final210_dqfd_c.csv` | 30 | `679a06ea9fa519e123dd661a179f08485f798bed4bc000c95364b4e4fc5b85ac` |
| `final210_dqfd_d.csv` | 30 | `ca15eb92192ab3c4dfbafc36de2af9fd8737cba97ba5bf632f993f0d06ac82ce` |
| `final210_dqfd_e.csv` | 30 | `8de6f9c9f9091390948a66320a86b30085199f1d67d882c29a747f1666750665` |
| `final210_dqfd_f.csv` | 30 | `2a8ab02a36feb81c07126a1bc0100ebeb84e0bb7696847cc16ebfa6f1117e49c` |
| `final210_dqfd_g.csv` | 30 | `165b817e8e73535311c2dc9cdfbeaac9d2295ae8ed7fa8020f6f7c1f11d1b767` |

### `relax600_bc_k3.csv` (kept privately)

100 rows, sha256 `f19ecdaf1f4b876d00f6115807c72e61b5c726e64f27492ebfa4e5e327625c96`

| chunk | rows | sha256 |
|---|---|---|
| `relax600_bc_k3_a.csv` | 25 | `487832867edc0d514c999cf37726641951bf9cd72f2e59a334fa1194dd7eed38` |
| `relax600_bc_k3_b.csv` | 25 | `ef0152fa92f16683b85440ceda0567b20882419ab05b3d56d6a480570bbd62a5` |
| `relax600_bc_k3_c.csv` | 25 | `43457bfd9088b04b69e47ec521a84eb63976e98feb4e0aeb46b6d7b4e5d7bde8` |
| `relax600_bc_k3_d.csv` | 25 | `baf089940d43c37c1a682b2584fa8d6cc69697d346fe5e470e9a60d3060c2da9` |

### `relax600_ppo_k3.csv` (kept privately)

100 rows, sha256 `b433d16e7efa5a802456095bf4f5d7f8d45d6700f65fa10bda64133a476ada53`

| chunk | rows | sha256 |
|---|---|---|
| `relax600_ppo_k3_a.csv` | 25 | `3affc9a44936c55696fc40b1250084f225d63219f7bff38e57e8366328523c92` |
| `relax600_ppo_k3_b.csv` | 25 | `e7375a2257ef3212148154666c18f5d653ce782c54306cf85a8406ea16fec49d` |
| `relax600_ppo_k3_c.csv` | 25 | `d00dca23616544d6503c761513ef0979b112b248442137c5f8e20dbaef5c254b` |
| `relax600_ppo_k3_d.csv` | 25 | `0e04798e6d51bfc55ce87e335d64fa9af2824b85d141861383b0ba43b6e5af0c` |
