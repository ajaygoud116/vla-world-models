# Current Limitations and Claims Policy

## Previously recorded evidence
1. State-based Behaviour Cloning trained on robomimic Lift PH; offline action MAE 0.06756 and RMSE 0.18529.
2. One 51-step closed-loop state-BC Panda Lift episode succeeded. This is not a success-rate estimate.
3. Replay generated 84x84 agentview images for 200 demonstrations (9,666 transitions) and checked current/next/action lengths.
4. Frozen CLIP image/text encoder and action decoder trained offline; validation action MAE 0.10906 and RMSE 0.22273. VLA closed-loop rollout remains unverified.

## Implementation status
- Added CLIP image transition extraction using official train/valid demo masks.
- Added residual action-conditioned latent dynamics and action-independent comparison.
- Added training, held-out metrics, unit tests, and latent random-shooting MPC utility.
- **World-model training and planning experiments have not been run.** Code is an implementation milestone, not experimental evidence.

## Current limitations
- Simulation only; no physical robot deployment.
- Only Panda and Lift; no second embodiment.
- Fixed instruction "Lift the cube."; no language diversity.
- State BC uses privileged object state and is not vision-only.
- VLA offline training recorded, but closed-loop rollout not verified.
- Replay used robosuite 1.5.2 while raw metadata records 1.5.0; exact fidelity unestablished.
- No wrist-camera stream validated.
- World model is a one-step CLIP-latent predictor; multi-step error and action sensitivity need evaluation.
- MPC is not connected to a verified closed-loop robosuite rollout.
- Latest Colab session reported Python 3.13.18, CPU-only PyTorch, no CUDA device, and missing nvidia-smi.

## Claims policy
Do not claim successful world-model training, action-conditioned predictive superiority, closed-loop VLA performance, successful MPC, reliable success rate, real-world deployment, cross-embodiment generalization, broad language understanding, or superiority to published baselines until controlled experiments establish them.
