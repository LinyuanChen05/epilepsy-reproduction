# Project data manifest

The local code bundle contains code, commands, documentation, and paper sources.
The large data/result files live on the server under:

```text
~/simulation/epilepsy_repro_full/
~/chb-mit/
~/code/epilepsy/
```

## What is where on the server

| Category | Path | Contents |
|---|---|---|
| Raw data | `~/chb-mit/` | CHB-MIT EDF files and summary annotations; public PhysioNet data, not redistributed in the code bundle |
| RepNet caches | `~/simulation/epilepsy_repro_full/repnet/` | int16 `.npy` EEG caches and `meta.json` |
| PDNet caches | `~/simulation/epilepsy_repro_full/pdnet/` | int16 `.npy` filtered EEG caches and `meta.json` |
| RepNet results | `~/simulation/epilepsy_repro_full/repnet_patient_runs/` | Baseline patient JSON, per-fold `probs.npz`, aggregate, threshold sweep |
| RepNet width ablations | `~/simulation/epilepsy_repro_full/repnet_patient_runs_w8/`, `..._w32/` | Narrow and wide model results/probabilities |
| PDNet results | `~/simulation/epilepsy_repro_full/pdnet_runs/` | Main 101-fold patient JSON and `probs.npz` |
| PDNet variants | `~/simulation/epilepsy_repro_full/pdnet_runs_auto6/`, `..._auto10/`, `..._auto30/`, `..._predonly_mseall_auto10/` | Alpha/epoch/prediction-only variants |
| PDNet detection summary | `~/simulation/epilepsy_repro_full/pdnet_detection_far.json` | Event-level and window-level detection FAR |
| Two-stage results | `~/simulation/epilepsy_repro_full/two_stage_results.json`, `two_stage_fixed*.json`, `two_stage_confidence_v2_c*.json`, `two_stage_fallback*.json` | Heterogeneous RepNet--PDNet evaluations |
| PDNet native replay | `~/simulation/epilepsy_repro_full/pdnet_native_two_stage_*.json` | Early / rescue / combined replay results |
| Gate pilots | `~/simulation/epilepsy_repro_full/pdnet_gate_e2e_pilot*/`, `..._frozen_rescue/` | Negative confirmation-gate pilots, patient JSON, gate probability NPZ, summaries |
| Other ablations | `~/simulation/epilepsy_repro_full/pdnet_calibration_*.json`, `pdnet_context_*/`, `repnet_ewc_meta_pilot/`, `repnet_meta_*/`, `pdnet_meta_*.json`, `pdnet_temporal_*/`, `pdnet_anomaly_results.json` | Calibration, context, continual-learning, meta, temporal, anomaly experiments |
| Deployment checkpoints | `~/simulation/epilepsy_repro_full/repnet_final/` | Final patient-specific RepNet checkpoint and deployment outputs |
| Server code copy | `~/code/epilepsy/` | Scripts used on the server |

## Packaging commands (server)

Check size first:

```bash
du -sh ~/simulation/epilepsy_repro_full ~/chb-mit ~/code/epilepsy
```

Package results/probabilities/JSON without the large int16 caches and checkpoints:

```bash
mkdir -p ~/epilepsy_delivery
tar -czf ~/epilepsy_delivery/epilepsy_results_and_probs.tar.gz \
  -C ~/simulation \
  --exclude='*.npy' --exclude='*.pt' --exclude='*.pth' \
  epilepsy_repro_full
```

Package the complete simulation directory, including caches and checkpoints:

```bash
tar -czf ~/epilepsy_delivery/epilepsy_repro_full_all.tar.gz \
  -C ~/simulation epilepsy_repro_full
```

Package the raw CHB-MIT data separately (large; public data):

```bash
tar -czf ~/epilepsy_delivery/chb_mit_raw.tar.gz \
  -C ~ chb-mit
```

Package the server code copy:

```bash
tar -czf ~/epilepsy_delivery/epilepsy_code_server.tar.gz \
  -C ~/code epilepsy
```

List the generated archives:

```bash
ls -lh ~/epilepsy_delivery
```

## Download from local Windows machine

After the archives are created on the server, download them with `scp`:

```bash
cd "C:\Users\天选5pro\Documents\Qoder\2026-12-02\33f42957"
scp xchen@<SERVER_IP>:epilepsy_delivery/epilepsy_results_and_probs.tar.gz .
scp xchen@<SERVER_IP>:epilepsy_delivery/epilepsy_repro_full_all.tar.gz .
scp xchen@<SERVER_IP>:epilepsy_delivery/epilepsy_code_server.tar.gz .
```

The package script `PACKAGE_SERVER_DATA.sh` performs the server-side packaging commands.
