import numpy as np
import jittor as jt

def tensor2numpy(x):
    if isinstance(x, jt.Var):
        return x.numpy()
    return x

def target2onehot(targets, n_classes):
    onehot = np.zeros((targets.shape[0], n_classes))
    onehot[np.arange(targets.shape[0]), targets] = 1
    return onehot