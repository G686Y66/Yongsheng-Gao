"""Recompute holdout metrics and verify every prediction and decision step."""
from pathlib import Path
import argparse
import json
import numpy as np
from predict import predict

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT/'model/PRSOV_160_equivalent.npz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', action='store_true', help='Check output/trained.npz')
    args = parser.parse_args()
    model = ROOT/'output/trained.npz' if args.trained else REFERENCE
    if args.trained:
        with np.load(model) as new, np.load(REFERENCE) as ref:
            for key in ('weights','initial_weights','weights_before_calibration',
                        'weights_after_calibration','lower','upper','current_lut',
                        'decay','threshold','epochs','seed_sequence'):
                np.testing.assert_array_equal(new[key], ref[key], err_msg=key)
    with np.load(ROOT/'data/sealed_outer_test.npz') as data:
        y, ids = data['y_original'], data['original_row_ids']
        pred, step = predict(model, data['differences'])
    results = ROOT/'results'
    recorded = np.loadtxt(results/'test_predictions.csv', delimiter=',', skiprows=1, dtype=int)
    np.testing.assert_array_equal(np.column_stack((ids,y,pred,step)),recorded)
    correct = pred == (y != 0)
    remaining = 1 - step / 66.0

    def metrics(mask):
        ok = correct[mask]
        lead = remaining[mask]
        return 100*np.array([ok.mean(),lead[ok].mean(),(lead*ok).mean()])

    groups = np.array([metrics((y == 0) | (y == g)) for g in range(1,8)])
    table = np.loadtxt(results/'test_by_group.csv', delimiter=',', skiprows=1)
    np.testing.assert_allclose(groups,table[:,1:],rtol=0,atol=1e-10)
    summary = json.loads((results/'test_summary.json').read_text())
    print('Accuracy, eta, S (%)')
    for name, values in [('seven_group_mean_pct',groups.mean(0)),
                         ('unique_pct',metrics(np.ones(len(y),dtype=bool)))]:
        np.testing.assert_allclose(values,summary[name],rtol=0,atol=1e-10)
        print(name,values)
    print('PASS:',len(y),'records')


if __name__ == '__main__':
    main()
