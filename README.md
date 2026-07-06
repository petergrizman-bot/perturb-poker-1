# perturb-poker-1

Poker44 (Bittensor SN126) bot-detection miner — **PT1Bag**, version 5.1.

Perturbation bag of six LightGBMs with jittered seeds, leaf counts and feature subsampling (colsample 0.65-0.85), rank-blended 70/30 with a 3-seed monotone XGBoost group.

## How the bag is built

Perturbation bag of six LightGBMs with jittered seeds, leaf counts and feature subsampling (colsample 0.65-0.85), rank-blended 70/30 with a 3-seed monotone XGBoost group.

Replica groups vote by **rank**; the bag replicas are perturbed copies (seeds / feature subsets / row subsets) of one strong core learner.

Post-processing is strictly rank-preserving: a monotone piecewise-linear remap
moves the deployment threshold to 0.5 (the validator rounds at 0.5), and a
batch safety budget caps the fraction of positive calls per batch without
reordering scores. AP and recall@FPR are therefore exactly the model's own
ranking quality.

## Signals

Features are computed ONLY from miner-visible behavioral fields (action
sequences, sizings relative to the big blind, timing-free structural
aggregates). No hole cards, board cards, hand outcomes, or player identifiers
are used. Chunk-size descriptors are included and the model is trained with
size-resampled groups, so scoring is stable from benchmark-size (30-40 hands)
up to live-size (80-105 hands) evaluation groups.

## Training corpus

Trained exclusively on the PUBLIC Poker44 benchmark releases
(`api.poker44.net/api/v1/benchmark`), plus pooled/subset resamples of those
same public groups. No validator-only data is used; the model attests to this
in its served manifest.

## Transparency

Every response carries a model manifest containing:

- `repo_url` + `repo_commit` — this repository at the serving commit;
- `implementation_files` + `implementation_sha256` — the exact serving files
  in this repo, content-hashed;
- `artifact_filename` + `artifact_sha256` — the trained-weights identity.
  Model weights stay out of source control; the manifest's artifact_sha256 identifies the exact served artifact;
- training-data statement and private-data attestations.

## Quickstart

```bash
python3 -m venv miner_env && miner_env/bin/pip install -r requirements.txt
# .env (never committed) provides wallet/hotkey/port/repo identity
miner_env/bin/python model/poker44_miner.py --netuid 126 \
    --wallet.name <wallet> --wallet.hotkey <hotkey> \
    --subtensor.network finney --axon.port <port>
```

Requires the Poker44 subnet framework (`poker44/` package from the official
subnet repo) importable at the repo root.

## License

MIT
