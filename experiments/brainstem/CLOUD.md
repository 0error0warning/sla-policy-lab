# Devin Cloud handoff / SLA-Brainstem

Only use a hosted Ubuntu VM with an NVIDIA T4. Do not use Local Hands, a laptop,
an external cloud provider, or a paid model API. Do not commit weights, caches,
logs, credentials, or generated artifacts. No changes to main or HCI.

1. In `0error0warning/sla-policy-lab`, fetch `origin demo/brainstem-lora`.
   Check out that branch (`git switch demo/brainstem-lora` or, for a narrow
   clone, `git switch --detach FETCH_HEAD` immediately after the fetch).
   Read [README.md](README.md). Record `git rev-parse HEAD`.
2. Run `nvidia-smi`. If the GPU is not attached, request a T4 and wait for
   approval. If the driver is missing, follow the official
   [GPU setup](https://docs.devin.ai/onboard-devin/environment/gpu-support)
   in this VM. A machine restart stops processes. Do not proceed without
   a working T4. Allow about 20 GB of free disk for wheels and model cache.
3. From the repo root:

   ```bash
   SLA_DEVIN_CLOUD=1 bash experiments/brainstem/cloud.sh smoke
   ```

   Confirm the four adapters train, losses are finite, the natural base and
   all six pairs generate, the five arms run, and replay passes. Inspect
   `utterances.csv` for empty output, task copying errors and missing behaviors.
   Smoke uses only one epoch; weak lexical scores are not a crash.
4. If the pipeline passed, run **one** pilot, not a hyperparameter sweep:

   ```bash
   SLA_DEVIN_CLOUD=1 bash experiments/brainstem/cloud.sh pilot
   ```

   If any stage fails, report the failing command, traceback and partial run
   directory. Do not switch models, change reward, change the detector, or
   silently fall back to CPU. If only analysis failed after `bank.json` was
   saved, use the README replay instructions without spending GPU time again.
5. Return the commit, GPU and peak allocated MiB, training losses, task and
   expression table (singles vs pairs vs natural), sample raw replies including
   failures, paired life differences, censoring, probes, and replay status in
   Chinese. Distinguish mechanical success from evidence for learning. If
   controls fail or language is unusable, report that explicitly. Attach
   `REPORT.md`, `utterances.csv`, `bank.json`, `lives.json`, `commit.txt`
   and `packages.txt` to the session for review; leave adapters in the VM.
