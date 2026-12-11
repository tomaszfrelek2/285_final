# Checkpoints

Split `tar.gz` archives (45 MB parts, to stay under GitHub's file-size limits).

| Archive | Restores to | Model |
|---|---|---|
| `base.tar.gz.part*` | `runs/base/ckpt.pt` | base flow model (stage 1) |
| `bridge_bb_r1.tar.gz.part*` | `runs/bridge_bb_r1/ckpt.pt` | map bridge, rollout fine-tuned (stage 4) |

Restore from the repo root:

```bash
cat checkpoints/base.tar.gz.part*         | tar -xzf -
cat checkpoints/bridge_bb_r1.tar.gz.part* | tar -xzf -
```

SHA-256 (prefix): base `9a98f24c72ce8403`, bridge_bb_r1 `03c947448744e1cd`.
