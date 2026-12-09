"""Write the five synthetic fold ONNX models used by tests.test_slim_framework.

Run with the b-hive interpreter (torch + onnx; the coffea image lacks onnx):
    python -I tests/make_onnx_fixture.py NEW_DIR
Fold f is a seeded linear softmax classifier strongly preferring class f, so a
row scored by the wrong fold model is detectable. 26 inputs = analysis FEATURES.
"""
import sys
from pathlib import Path
import torch

N_FEATURES, N_CLASSES, FOLDS = 26, 6, 5

if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True)
    for f in range(FOLDS):
        torch.manual_seed(100 + f)
        lin = torch.nn.Linear(N_FEATURES, N_CLASSES)
        with torch.no_grad():
            lin.weight.mul_(0.3)
            lin.bias.zero_(); lin.bias[f % N_CLASSES] = 1.5
        model = torch.nn.Sequential(lin, torch.nn.Softmax(dim=1)).eval()
        torch.onnx.export(model, torch.zeros(2, N_FEATURES), str(out / f'fold_{f}.onnx'), opset_version=17,
                          input_names=['features'], output_names=['probabilities'],
                          dynamic_axes={'features': {0: 'batch'}, 'probabilities': {0: 'batch'}})
    print(sorted(p.name for p in out.iterdir()))
