import numpy as np
import jittor as jt

class iData(object):
    train_data = None
    train_targets = None
    test_data = None
    test_targets = None
    use_path = False

class iCIFAR10(iData):
    nb_classes = 10
    def download_data(self):
        from jittor.dataset import CIFAR10
        train_dataset = CIFAR10(train=True, download=True)
        test_dataset = CIFAR10(train=False, download=True)
        self.train_data = train_dataset.data
        self.train_targets = np.array(train_dataset.targets)
        self.test_data = test_dataset.data
        self.test_targets = np.array(test_dataset.targets)

class iCIFAR100(iData):
    nb_classes = 100
    def download_data(self):
        from jittor.dataset import CIFAR100
        train_dataset = CIFAR100(train=True, download=True)
        test_dataset = CIFAR100(train=False, download=True)
        self.train_data = train_dataset.data
        self.train_targets = np.array(train_dataset.targets)
        self.test_data = test_dataset.data
        self.test_targets = np.array(test_dataset.targets)

class iImageNet(iData):
    nb_classes = 1000
    use_path = True
    def download_data(self):
        # 预留 ImageNet 接口，防止 data_manager 报错
        self.train_data = []
        self.train_targets = []
        self.test_data = []
        self.test_targets = []