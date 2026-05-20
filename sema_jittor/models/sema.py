import logging
import numpy as np
import jittor as jt
from jittor import nn, optim
from tqdm import tqdm
from utils.inc_net import SEMAVitNet
from models.base import BaseLearner
from backbone.sema_block import SEMAModules

class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = SEMAVitNet(args, True)
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args.get("weight_decay", 0.0005)
        self.min_lr = args.get("min_lr", 1e-8)
        self.args = args

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        
        if self._cur_task == 0:
            self._network.fc = nn.Linear(768, self._total_classes)
        
        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.train_loader = train_dataset.set_attrs(batch_size=self.batch_size, shuffle=True, num_workers=4)

        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        self.test_loader = test_dataset.set_attrs(batch_size=self.batch_size, shuffle=False, num_workers=4)

        self._train(self.train_loader, self.test_loader)

    def _train(self, train_loader, test_loader):
        self.update_optimizer_and_scheduler()
        
        # 记录训练集长度
        train_len = len(train_loader)
        if train_len == 0:
            logging.error("训练集为空！请检查数据是否成功加载。")
            return
            
        for epoch in range(self.args['func_epoch']):
            self._network.train()
            losses, correct, total = 0.0, 0, 0
            
            for _, inputs, targets in train_loader:
                outputs = self._network(inputs)["logits"][:, :self._total_classes]
                loss = nn.cross_entropy_loss(outputs, targets)
                self.optimizer.step(loss)
                
                losses += loss.item()
                preds = jt.argmax(outputs, dim=1)[0]
                correct += (preds == targets).sum().item()
                total += targets.shape[0]
            
            # 安全锁：确保不会出现 ZeroDivisionError
            train_acc = (correct / total * 100) if total > 0 else 0.0
            loss_avg = (losses / train_len) if train_len > 0 else 0.0
            
            test_acc = self._compute_accuracy(self._network, test_loader)
            logging.info(f"Epoch {epoch+1}/{self.args['func_epoch']} - Loss: {loss_avg:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")

    def update_optimizer_and_scheduler(self):
        params = [p for p in self._network.parameters() if not p.is_stop_grad()]
        self.optimizer = optim.SGD(params, lr=self.init_lr, momentum=0.9, weight_decay=self.weight_decay)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for _, inputs, targets in loader:
            outputs = model(inputs)["logits"][:, :self._total_classes]
            preds = jt.argmax(outputs, dim=1)[0]
            correct += (preds == targets).sum().item()
            total += targets.shape[0]
            
        return (correct / total * 100) if total > 0 else 0.0