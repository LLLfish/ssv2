# SaySee v2 reconstruction, 2026-12-15

Run from the repository root after activating your environment.
The sibling saysee-reproduction directory contains the historical snapshot.
Appendix A prompts are in src/saysee/prompts.py and results/prompts.json.
Bicubic short-side enlargement uses nearest integer dimensions and preserves aspect ratio.
The PE vendor checkout is a clean local clone of revision 3e352cca660658d4b5c90f42a7808b11469e4c66.

## Runbook

    source env.sh
    python check_v2.py
    python -m unittest g14.pe_g14.test_format_refs
    screen -ls
    tail -n 8 logs/v2.log

The two CPU text builds use g14.pe_g14.saysee_g14 and g14.moevie.saysee_moevie
with build-say --device cpu --output results/{pe,moe}/say.pt respectively.
Their exit codes are logs/pe2.status and logs/moe.status.
The original pe.status records a failed source check before the clean clone.
Run python rebuild.py prepare before creating a new delta cache.
The current queue (bash queue.sh) holds logs/v2.lock and starts replay on CPU.
It then waits for GPU memory, re-encodes only changed small images and scores again.
See logs/queue.status for the completion code. An interrupted queue can be resumed
with the same shell script when no other instance is active.

## Result interpretation

results/{pe,moe}/legacy_refs_replay.json uses original visual embeddings.
legacy_refs_bicubic.json replaces only images with short side under 448.
old_say and say use the same input features in each file. see also changes temperature
selection vs old published local results. format, type and content are single-family ablations.
held_rms uses raw units relative to the reference condition before and after correction.
The old 160 fit format originals are split 106/54, refitted on 160, evaluated on 80.
Type and content use half the old val rows for temperature and half for holdout.
This is source-matched diagnostic replay only. Full Appendix B requires new references,
including RAW and mobile sources, Hypersim, ScreenSpot and DocLayNet, independent deduplication
and a fresh feature extraction. Never publish legacy-pool results as full v2 replication.

## Reference requirements

Run python audit_refs.py work/manifests to compare the current pool with Tables S2-S3.
results/reference_inventory.json is the initial audit. The 240 existing originals come
from Wikimedia Commons. Their 31,920 variants are retained for controlled replay only.
Use a separate directory for any new pool. Each row must give path, ref_id, family,
condition, split (fit/val), and source. All 133 format rows for a given original share one
split and path. The strict 211 fit originals imply 140 prototype / 71 tuning, refitted
on 211. The other 80 are for held-out reporting only. Type and content holdouts are split
in half separately. Check RAW handling, source quotas, original image IDs, duplicate
clusters, shared photo pool and blind test separation before declaring protocol parity.
