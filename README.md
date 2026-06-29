---
title: Generals.io Model Demo
emoji: ⚔️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# generals.io model demo

Play a live game of generals.io against a trained ResNet policy. FastAPI
server + in-memory game sessions + a background tick loop; the browser polls
`/state`. CPU inference.

The model code (`model.py`, `replay_to_tensor.py`), the checkpoint
(`model-checkpoint/*.pt`), and starting-board replays (`data-val/*.gioreplay`)
are bundled into this Space so it is fully self-contained.
