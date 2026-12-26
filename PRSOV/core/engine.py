"""Validated native implementation of the supplied SNN training algorithm."""
import ctypes

import pathlib
import subprocess

import numpy as np




ROOT=pathlib.Path(__file__).resolve().parent
LIB_PATH=ROOT/'native_kernel.so'
_LIB=None

def build():
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',
                    '-ffp-contract=off','-fno-fast-math',
                    str(ROOT/'native_kernel.cpp'),'-o',str(LIB_PATH)],check=True)

def library():
    global _LIB
    if _LIB is None:
        if not LIB_PATH.exists():build()
        _LIB=ctypes.CDLL(str(LIB_PATH))
        i=ctypes.c_int; d=ctypes.c_double
        a=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        f=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        _LIB.train_fixed.argtypes=[a,a,i,i,a,i,a,f,f,d,d,d,i,i]
        _LIB.train_fixed.restype=None
        _LIB.infer.argtypes=[a,i,i,a,i,f,d,d,a,a,f]
        _LIB.infer.restype=None
    return _LIB

def train(weights,p,c,epochs):
    library().train_fixed(c['xt'],c['yt'],len(c['yt']),c['xt'].shape[1],
                          weights,weights.shape[1],c['target'],c['suppress'],
                          c['current'],c['decay'],p.vth,p.lr,p.step,epochs)
    return weights

def infer(weights,p,c):
    n=len(c['ye']);pred=np.empty(n,np.int64);decision=np.empty(n,np.int64)
    score=np.empty(n,np.float64)
    library().infer(c['xe'],n,c['xe'].shape[1],weights,weights.shape[1],
                    c['current'],c['decay'],p.vth,pred,decision,score)
    return pred,decision,score
