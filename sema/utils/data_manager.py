import numpy as np
import jittor as jt
from jittor.dataset import Dataset
from jittor import transform
from PIL import Image
from utils.data import iCIFAR10, iCIFAR100, iImageNet

class DummyDataset(Dataset):
    def __init__(self, images, labels, trsf, use_path=False):
        super().__init__()
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path
        self.set_attrs(total_len=len(self.images))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if isinstance(index, np.ndarray) or hasattr(index, 'item'):
            index = index.item()
        idx = int(index)
        
        image = self.images[idx]
        label = int(np.asarray(self.labels[idx]).item())
        
        if isinstance(image, np.ndarray):
            if image.shape[-1] == 3 or image.shape[-1] == 1:
                image = Image.fromarray(image.astype('uint8'))
                
        if self.trsf:
            image = self.trsf(image)
            
        return idx, image, label

class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment):
        self.dataset_name = dataset_name
        self._setup_data(dataset_name, shuffle, seed)
        self._increments = [init_cls]
        while sum(self._increments) < self.nb_classes:
            self._increments.append(increment)
        self.nb_tasks = len(self._increments)

    def _setup_data(self, dataset_name, shuffle, seed):
        idata = _get_idata(dataset_name)
        idata.download_data()
        
        self.train_data = np.array(idata.train_data)
        self.train_targets = np.array(idata.train_targets).flatten().astype(int)
        self.test_data = np.array(idata.test_data)
        self.test_targets = np.array(idata.test_targets).flatten().astype(int)
        
        self.nb_classes = idata.nb_classes
        self._class_order = np.arange(self.nb_classes)
        if shuffle:
            np.random.seed(seed)
            self._class_order = np.random.permutation(self.nb_classes)
            
        self.train_targets = _map_new_class_index(self.train_targets, self._class_order)
        self.test_targets = _map_new_class_index(self.test_targets, self._class_order)

    def get_dataset(self, indices, source, mode, appendent=None, ret_data=False):
        if source == 'train':
            x, y = self.train_data, self.train_targets
        else:
            x, y = self.test_data, self.test_targets
        
        if appendent is not None:
            appendent_x, appendent_y = appendent
            x, y = np.concatenate([x, appendent_x]), np.concatenate([y, appendent_y])

        data, targets = [], []
        indices = np.array(indices).flatten().tolist()
        
        for idx in indices:
            target_idx = int(idx)
            class_data, class_targets = _select(x, y, low_range=target_idx, high_range=target_idx+1)
            if len(class_data) > 0:
                data.append(class_data)
                targets.append(class_targets)
                
        if len(data) > 0:
            data, targets = np.concatenate(data), np.concatenate(targets)
        else:
            data, targets = np.array([]), np.array([])
        
        if ret_data:
            return data, targets
            
        if mode == 'train':
            trsf = transform.Compose([
                transform.Resize((224, 224)),
                transform.RandomHorizontalFlip(),
                transform.ToTensor(),
                transform.ImageNormalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
            ])
        else:
            trsf = transform.Compose([
                transform.Resize((224, 224)),
                transform.ToTensor(),
                transform.ImageNormalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
            ])
            
        return DummyDataset(data, targets, trsf, use_path=False)

    def get_task_size(self, task):
        return self._increments[task]

def _get_idata(dataset_name):
    name = str(dataset_name).lower()
    # 核心修复点：将 cifar224 强制指向 CIFAR100，防止它去加载不存在的 ImageNet
    if 'cifar100' in name or 'cifar224' in name:
        return iCIFAR100()
    elif 'cifar10' in name:
        return iCIFAR10()
    return iImageNet()

def _map_new_class_index(y, order):
    order_list = order.tolist() if isinstance(order, np.ndarray) else list(order)
    new_y = [order_list.index(int(np.asarray(i).item())) for i in y]
    return np.array(new_y).astype(int)

def _select(x, y, low_range, high_range):
    low_range = int(low_range)
    high_range = int(high_range)
    y = y.flatten()
    idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
    return x[idxes], y[idxes]