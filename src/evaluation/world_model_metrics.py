"""Evaluation helpers for latent dynamics and action sensitivity."""
import numpy as np
def latent_prediction_metrics(predictions:np.ndarray,targets:np.ndarray)->dict:
    if predictions.shape!=targets.shape: raise ValueError('prediction/target shape mismatch')
    err=predictions-targets
    cosine=np.sum(predictions*targets,axis=-1)/(np.maximum(np.linalg.norm(predictions,axis=-1)*np.linalg.norm(targets,axis=-1),1e-12))
    return {'mse':float(np.mean(err**2)),'mae':float(np.mean(np.abs(err))),'cosine_similarity':float(np.mean(cosine))}
def action_sensitivity(model,latent,action_a,action_b)->float:
    import torch
    with torch.no_grad(): return float(torch.mean(torch.abs(model(latent,action_a)-model(latent,action_b))).item())
