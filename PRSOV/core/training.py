import numpy as np
from dataclasses import replace
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from .engine import train, infer
from . import tables as core

SEED = [32143, 2026121701, 0]
RAW = np.random.default_rng(SEED).integers(0,100,size=(2,512),dtype=np.int64)
AXIS = ADDRESS = np.linspace(-1.,1.,512)
KNOTS = np.array([-1., -.45, -.22, -.10, -.045, 0., .045, .10, .22, .45, 1.])

def initial_weights(config):
    lo0, hi0, lo1, hi1 = config["init"]
    lows, highs = np.array([lo0, lo1])[:, None], np.array([hi0, hi1])[:, None]
    base = lows + (RAW * (highs - lows) + 49) // 99
    m0, m1, a0, a1, center, width = config["profile"]
    b0, b1, center2, width2 = config["aux"]
    bell = np.exp(-.5 * ((ADDRESS - center) / width) ** 2)
    bell2 = np.exp(-.5 * ((ADDRESS - center2) / width2) ** 2)
    offset = np.interp(ADDRESS, KNOTS, config["knots"])
    adjustment = np.array([m0*ADDRESS+a0*bell+b0*bell2+offset, m1*ADDRESS+a1*bell+b1*bell2-offset])
    return np.ascontiguousarray(np.clip(base+np.rint(adjustment).astype(np.int64), 0, 255))



def emphasize_errors(weights,p,cache,x,y,repeats,c):
    if not (c["miss_extra"] or c["false_alarm_extra"]):
        return
    pred,_,_=infer(weights,p,{**cache,"xe":x,"ye":y})
    reps=repeats+(y==1)*(pred==0)*c["miss_extra"]+(y==0)*(pred==1)*c["false_alarm_extra"]
    cache["xt"]=np.repeat(x,reps,axis=0)
    cache["yt"]=np.repeat(y,reps)



def calibrate(w,c):
    vals=w.astype(float)
    centers=np.interp(AXIS,[-.35,0.,.35],c["address"])
    diff=vals-vals[::-1]
    shifts=np.array(c["bias"])[:,None]+(np.array(c["gain"])[:,None]-1)*(vals-160.)
    vals=vals+shifts+c["contrast"]*diff+np.stack([centers,-centers])
    return np.ascontiguousarray(np.clip(np.rint(vals),0,255).astype(np.int64))



def adjust(w, recipe, calibration):
    source, *nodes = recipe
    start = calibrate(w, calibration) if source == 0 else w
    offsets = np.asarray(nodes).reshape(2, -1)
    curves = np.stack([np.interp(AXIS, np.array([-1., -.67, -.49, -.35, -.23, -.12, -.055, 0., .055, .12, .22, .34, .50, .72, 1.]), row) for row in offsets])
    return np.clip(start + np.rint(curves).astype(np.int64), 0, 255)



def fit(c,d,y,idx,config):
    lo,hi,b0,b1,steps,warm,full,amount,contrast,tc,ratio,shift,lr,ep=c
    p0=core.Parameters(**config["active_training"]["p"])
    p=replace(p0,lr=p0.lr*lr,stdp_tc=p0.stdp_tc*tc,ratio=p0.ratio*ratio,shift=p0.shift+shift)
    x=np.rint((np.clip(np.where(d>=0,d/hi,d/lo),-1,1)+1)*.5*p.norm_col).astype(np.int64)
    xt=x[idx];labels=y[idx];yt=(labels!=0).astype(np.int64)
    base=config["active_training"]
    reps=np.where(labels==0,base["normal_repeats"],np.where(labels==4,base["fault4_repeats"],1))
    target,suppress,lut,decay=core.kernel_tables(p)
    cache=dict(xt=np.repeat(xt,reps,axis=0),yt=np.repeat(yt,reps),target=target,suppress=suppress,current=lut,decay=decay)
    initial=initial_weights(base)
    delta=(contrast-1.)*(initial.astype(float)-initial[::-1])*.5
    initial=np.clip(initial+np.rint(delta).astype(np.int64)+np.array([b0,b1])[:,None],0,255)
    w=initial.copy()
    t0,s0,_,_=core.kernel_tables(p,steps=steps)
    train(w,p,{**cache,"xt":np.ascontiguousarray(cache["xt"][:,:steps]),"target":t0,"suppress":s0},warm)
    emphasize_errors(w,p,cache,xt,yt,reps,base)
    train(w,p,cache,full)
    adjusted=np.clip(w+np.rint(amount*(adjust(w,config["offsets"],config["calibration"])-w)).astype(np.int64),0,255)
    final=train(adjusted.copy(),p,cache,ep)
    return x,-lo,hi,p,cache,initial,w,adjusted,final



def prefix_matrix(x,ends,decay):
    row,t=np.where(np.arange(x.shape[1])[None,:]<=ends[:,None])
    weights=decay**(ends[row]-t)
    return sparse.coo_matrix((weights,(row,x[row,t])),shape=(len(x),512)).tocsr()


def quantize(currents,lut,initial):
    levels=np.unique(lut)
    bins=np.array([int(np.flatnonzero(lut==value)[0]) for value in levels])
    q=bins[np.searchsorted((levels[:-1]+levels[1:])*.5,currents)]
    return (8*q+initial%8).astype(np.int64)


def voltage(x,currents,decay):
    v=currents[:,x].copy()
    for t in range(1,x.shape[1]):
        v[:,:,t]+=decay*v[:,:,t-1]
    return v


def trajectory(config,x,y,p,cache,w,stops,reference):
    gate,temp,margin,cost,ridge,smooth,mix,normal_weight,cap=config
    theta=reference*gate;lut=cache["current"];limit=lut.max()
    tau=theta*temp
    initial=lut[w//8]/limit
    u=initial.copy()
    n=len(y);binary=(y!=0).astype(np.int64)
    weights=np.where(binary==0,normal_weight/(binary==0).sum(),(1-normal_weight)/(binary!=0).sum())
    signs=np.stack([1.-2*binary,2*binary-1.],axis=1)
    ids=np.arange(n);times=np.arange(1,67)/66
    for stage in range(1,max(stops)+1):
        # Use the same discrete current values as the deployed detector to select the
        # time point for each record. A label is used only for its training record.
        q=quantize(limit*u,lut,w)
        v=voltage(x,lut[q//8],cache["decay"])
        pos=v[binary,ids,:cap];neg=v[1-binary,ids,:cap]
        loss=np.logaddexp(0.,((1+margin)*theta-pos)/tau)+np.logaddexp(0.,(neg-(1-margin)*theta)/tau)+cost*times[:cap]
        ends=loss.argmin(1)
        h=prefix_matrix(x,ends,cache["decay"])*(limit/tau);ht=h.T.tocsr()
        def objective(vec):
            response=vec.reshape(2,512)
            slack=margin/temp-signs*(h@response.T-1./temp)
            val=(weights[:,None]*np.logaddexp(0.,slack)).sum()
            grad=(ht@(-signs*weights[:,None]*expit(slack))).T.copy()
            diff=response-initial;neighbor=np.diff(diff,axis=1)
            val+=(ridge*np.square(diff).sum()+smooth*np.square(neighbor).sum())/(2*512)
            grad+=(ridge/512)*diff
            pen=(smooth/512)*neighbor
            grad[:,1:]+=pen;grad[:,:-1]-=pen
            return val,grad.ravel()
        solved=minimize(objective,u.ravel(),jac=True,bounds=[(0.,1.)]*1024,method="L-BFGS-B",
                        options=dict(maxiter=65,ftol=2e-7,gtol=2e-5,maxcor=5))
        if not solved.success and solved.status!=1:raise RuntimeError(solved.message)
        u=(1-mix)*u+mix*solved.x.reshape(2,512)
        if stage in stops:
            yield stage,quantize(limit*u,lut,w)
