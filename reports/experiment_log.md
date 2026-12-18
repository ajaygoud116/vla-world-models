# Experiment Log

## BC-Panda-Lift-001 — State-based BC offline baseline
Status: recorded notebook experiment; repository entry-point reproduction pending.
- robomimic Lift PH: 200 demos; official 180/20 split; 8,640/1,026 transitions.
- Input 33D robot/object state; output 7D Panda action; MLP 256/256; AdamW lr 1e-3, wd 1e-5; batch 256; 60 epochs; seed 42.
- Best epoch 13; normalized validation MSE 0.171255; action MAE 0.067562; RMSE 0.185287; gripper MAE 0.209197.
- Validation degradation after early best epoch indicates overfitting. Offline metrics do not establish task success.

## BC-Panda-Lift-002 — First learned state-BC rollout
Status: one successful episode; not a success-rate evaluation.
- 51 steps; normalized reward 1.0; environment success true.
- Cube height 0.8303 m initially, 0.841452 m finally; table height 0.8000 m.
- Lift threshold 0.8400 m; final clearance above threshold approximately 1.45 mm.
- Dataset and evaluation controller reference frame: world. Repeated seeded evaluation is required.

## DATA-PH-REPLAY-001 — Agentview replay
Status: completed in earlier Colab run.
- Raw PH file: 200 demos; 9,666 transitions. Derived output ph_agentview_84.hdf5; 84x84 RGB.
- Both obs/agentview_image and next_obs/agentview_image inspected; action/image lengths matched.
- Replay: robosuite 1.5.2, MuJoCo 3.9.0; raw metadata robosuite 1.5.0. Exact replay fidelity not established.

## VLA-Panda-Lift-001 — Frozen CLIP offline action decoder
Status: offline training completed; closed-loop rollout pending.
- Encoder openai/clip-vit-base-patch32, frozen; normalized 512D image and text features.
- Input 1024D concatenated image/instruction; decoder 1024 -> 512 -> 256 -> 7.
- Official split 8,640/1,026. Best epoch 57; normalized validation loss 0.465654; action MAE 0.10905665; RMSE 0.22272594.
- Per-dimension MAE: x 0.11081, y 0.08389, z 0.18394, rotX 0.01536, rotY 0.02215, rotZ 0.03454, gripper 0.31271.
- One fixed instruction; no language generalization claim. Not an OpenVLA reproduction.

## WAM-Panda-Lift-001 — Action-conditioned latent dynamics
Status: code implemented; experiment not run.
- Frozen CLIP transition extraction preserves official demo masks and (obs_t, action_t, next_obs_t) alignment.
- Residual action-conditioned dynamics compared with an action-independent predictor.
- Train-only normalization and held-out latent MSE/MAE implemented. No numerical result available.

## PLAN-Panda-Lift-001 — Latent random-shooting MPC
Status: utility implemented; simulator integration/evaluation not run.
- Samples bounded action sequences and scores predicted final CLIP latent against a supplied goal-image embedding.
- Returns first action only; no closed-loop task success claim.

## Runtime note
Latest Colab runtime reported Python 3.13.18, torch 2.14.1+cpu, torch.version.cuda=None, CUDA unavailable, no nvidia-smi and no /dev/nvidia0. NumPy dependency conflicts were present. No new GPU experiment was run.
