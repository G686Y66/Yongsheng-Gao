"""Use the same frozen SNN on any group; accepts 66 precomputed differences per record."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def predict(detector, differences):
    rows = np.asarray(differences, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.ndim != 2 or rows.shape[1] != 66 or not np.isfinite(rows).all():
        raise ValueError("Expected finite, precomputed feature differences with shape (records, 66)")
    with np.load(detector, allow_pickle=False) as model:
        weights = model["weights"]
        if weights.shape != (2, 512) or weights.dtype != np.uint8:
            raise ValueError("Invalid weight matrix")
        if hashlib.sha256(weights.tobytes()).hexdigest() != model["weight_sha256"].item():
            raise ValueError("Weight checksum mismatch")
        lo, hi = float(model["lower"]), float(model["upper"])
        decay, theta = float(model["decay"]), float(model["threshold"])
        lut = model["current_lut"]
    classes = np.empty(len(rows), dtype=np.uint8)
    decisions = np.empty(len(rows), dtype=np.uint8)
    for start in range(0,len(rows),256):
        x=rows[start:start+256]
        scaled=np.where(x>=0, x/hi, x/(-lo))
        addr=np.rint((np.clip(scaled,-1,1)+1)*.5*511).astype(int)
        currents=lut[weights[:,addr]//8]
        v=np.empty_like(currents)
        v[:,:,0]=currents[:,:,0]
        for t in range(1,66):
            v[:,:,t]=v[:,:,t-1]*decay+currents[:,:,t]
        crossed=np.any(v>=theta,axis=0)
        natural=crossed.any(axis=1)
        first=crossed.argmax(axis=1)
        k=np.arange(len(x))
        at_crossing=v[1,k,first]>v[0,k,first]
        by_time=v.transpose(1,2,0).reshape(len(x),132)
        at_end=by_time.argmax(1)%2
        classes[start:start+len(x)]=np.where(natural,at_crossing,at_end)
        decisions[start:start+len(x)]=np.where(natural,first,66)
    return classes,decisions


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("differences",type=Path,help="NPY matrix or NPZ with a differences array")
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    if a.differences.suffix.lower()==".npz":
        with np.load(a.differences,allow_pickle=False) as data:
            x=data["differences"]
    else:
        x=np.load(a.differences,allow_pickle=False)
    pred,dec=predict(a.model,x)
    np.savez_compressed(a.output,predictions=pred,decisions=dec)
