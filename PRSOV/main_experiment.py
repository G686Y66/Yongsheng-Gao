"""Fit the fixed 160-epoch detector using development records only."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import numpy as np
from core.training import fit, trajectory, SEED

ROOT = Path(__file__).resolve().parent


def main():
    config = json.loads((ROOT/'config.json').read_text())
    choice = config['choice']
    recipe = choice['training_recipe']
    epochs = sum(recipe[i] for i in (5, 6, 13))
    if epochs != choice['stdp_epochs'] or choice['extra_epochs']:
        raise ValueError('Expected fixed STDP schedule without post-calibration epochs')
    with np.load(ROOT/'data/development.npz') as data:
        d, y = data['differences'], data['y_original']
    if d.shape != (6400,66) or not np.isfinite(d).all():
        raise ValueError('Invalid development matrix')
    order = np.random.default_rng([32143,2026121702]).permutation(len(y))
    x, lo, hi, p, cache, initial, _, _, w = fit(recipe,d,y,order,config)
    reference = p.vth * config['factor'] * config['multiplier']
    _, adjusted = next(trajectory(choice['parameters'],x[order],y[order],p,cache,w,
                                  {choice['calibration_rounds']},reference))
    weights = adjusted.astype(np.uint8)
    dest = ROOT/'output'/'trained.npz'
    dest.parent.mkdir(exist_ok=True)
    digest = hashlib.sha256(weights.tobytes()).hexdigest()
    np.savez_compressed(dest, weights=weights, weight_sha256=digest,
        initial_weights=initial.astype(np.uint8), weights_before_calibration=w.astype(np.uint8),
        weights_after_calibration=weights, lower=lo, upper=hi, current_lut=cache['current'],
        decay=cache['decay'], threshold=reference*choice['threshold_multiplier'],
        epochs=epochs, seed_sequence=SEED, config_json=json.dumps(config,sort_keys=True))
    print(dest, digest)


if __name__ == '__main__':
    main()
