"""Extract frozen CLIP image latents for aligned robomimic transitions."""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py, numpy as np, torch
from transformers import CLIPModel, CLIPProcessor

def names(ds): return [x.decode() if isinstance(x,bytes) else str(x) for x in ds[:]]
def encode(images,model,processor,device,batch_size):
    chunks=[]
    for start in range(0,len(images),batch_size):
        inputs=processor(images=list(images[start:start+batch_size]),return_tensors='pt')
        with torch.no_grad():
            feat=model.get_image_features(pixel_values=inputs['pixel_values'].to(device))
            if hasattr(feat,'pooler_output'): feat=feat.pooler_output
            feat=torch.nn.functional.normalize(feat,dim=-1)
        chunks.append(feat.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks,axis=0)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--hdf5',required=True); p.add_argument('--out',default='data/cache/lift_clip_transitions.npz')
    p.add_argument('--model',default='openai/clip-vit-base-patch32'); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--device',default='auto')
    a=p.parse_args(); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    processor=CLIPProcessor.from_pretrained(a.model); model=CLIPModel.from_pretrained(a.model).to(device).eval(); output={}
    with h5py.File(a.hdf5,'r') as f:
        if 'data' not in f or 'mask' not in f: raise KeyError('HDF5 needs data and official mask groups')
        for split in ('train','valid'):
            if split not in f['mask']: raise KeyError(f'mask/{split} missing')
            obs_all=[]; nxt_all=[]; act_all=[]
            for demo_name in names(f['mask'][split]):
                demo=f['data'][demo_name]
                obs=demo['obs/agentview_image'][:]; nxt=demo['next_obs/agentview_image'][:]; act=demo['actions'][:]
                if len(obs)!=len(nxt) or len(obs)!=len(act): raise ValueError(f'{demo_name}: obs/next/action mismatch')
                obs_all.append(obs); nxt_all.append(nxt); act_all.append(act)
            obs=np.concatenate(obs_all); nxt=np.concatenate(nxt_all); act=np.concatenate(act_all).astype(np.float32)
            output[f'{split}_obs']=encode(obs,model,processor,device,a.batch_size)
            output[f'{split}_next_obs']=encode(nxt,model,processor,device,a.batch_size)
            output[f'{split}_actions']=act
            print(f'{split}: demos={len(obs_all)}, transitions={len(act)}, latent={output[f"{split}_obs"].shape}')
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(out,**output); print(f'Wrote {out}')
if __name__=='__main__': main()
