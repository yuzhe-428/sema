import jittor as jt
import numpy as np

class BaseLearner(object):
    def __init__(self, args):
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network = None
        
        # Jittor 默认会自动管理设备，如果检测到 CUDA 就会用 GPU
        self._device = "cuda" if jt.has_cuda else "cpu"
        
        self.topk = 5
        self.args = args

    def after_task(self):
        pass

    def incremental_train(self, data_manager):
        pass

    def _train(self, train_loader, test_loader):
        pass

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            outputs = model(inputs)["logits"]
            predicts = jt.argmax(outputs, dim=1)[0]
            correct += (predicts == targets).sum().item()
            total += len(targets)
        return np.around(correct * 100 / total, decimals=2)

    def _evaluate(self, loader):
        # 基础的预测逻辑
        self._network.eval()
        y_pred, y_true = [], []
        for i, (_, inputs, targets) in enumerate(loader):
            outputs = self._network(inputs)["logits"]
            predicts = jt.argmax(outputs, dim=1)[0]
            y_pred.append(predicts.numpy())
            y_true.append(targets.numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)