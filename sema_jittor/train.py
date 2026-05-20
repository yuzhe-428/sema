import json
import argparse
import jittor as jt
from jittor import nn
import os
import logging
import sys

# ===================== 华为云适配：路径+权限 =====================
# 强制把项目根目录加入 sys.path，解决导入失败
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# 华为云建议工作目录：/home/ma-user/work/
WORK_DIR = "/home/ma-user/work/"
os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)

# ===================== 补丁区：Jittor MultiheadAttention =====================
class JittorMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=None, dropout=0.0, bias=True, **kwargs):
        super().__init__()
        if isinstance(embed_dim, dict) or hasattr(embed_dim, 'get'):
            embed_dim = embed_dim.get('d_model', embed_dim.get('embed_dim', 768))
        embed_dim = int(embed_dim) if embed_dim is not None else 768
        num_heads = int(num_heads) if num_heads is not None else 8
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop, self.attn_drop = nn.Dropout(dropout), nn.Dropout(dropout)

    def execute(self, query, key=None, value=None, need_weights=False, attn_mask=None, **kwargs):
        key = key if key is not None else query
        value = value if value is not None else query
        B, N, C = query.shape
        qkv = self.qkv(query).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return (x, attn) if need_weights else (x, None)

nn.MultiheadAttention = JittorMultiheadAttention

# ===================== 补丁区：CrossEntropy =====================
orig_ce_loss = nn.cross_entropy_loss
def safe_cross_entropy(output, target, **kwargs):
    if output.ndim == 3:
        output = output[:, 0]
    if target.ndim > 1:
        target = target.flatten()
    return orig_ce_loss(output, target, **kwargs)

nn.cross_entropy_loss = safe_cross_entropy

# ===================== 补丁区：AE、Records =====================
try:
    from backbone.sema_components import AE, Records
    AE.compute_reconstruction_loss = lambda self, x: ((self.execute(x) - x) ** 2).mean()

    def records_add_record(self, record):
        if record is not None:
            self.records.append(record)
            self._curr_len = len(self.records)

    orig_records_init = Records.__init__
    def safe_records_init(self, **kwargs):
        orig_records_init(self, **kwargs)
        self._curr_len = 0
        if not hasattr(self, 'records'):
            self.records = []

    Records.__init__ = safe_records_init
    Records.add_record = records_add_record
except ImportError:
    pass

# ===================== 华为云适配：GPU 强制启用 =====================
if jt.has_cuda:
    jt.flags.use_cuda = 1
    jt.flags.cuda_arch = 75  # Pnt1 GPU 适配
    logging.info("✅ 华为云 GPU 已启用")
else:
    logging.warning("⚠️ 未检测到 CUDA，使用 CPU（会很慢）")

# ===================== 导入模块 =====================
from utils.data_manager import DataManager
from utils.factory import get_model

# ===================== 日志 =====================
def setup_logging(config_name):
    log_dir = os.path.join(WORK_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, os.path.basename(config_name).replace('.json', '.log'))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [Sema-Jittor] %(message)s',
        handlers=[logging.FileHandler(log_filename), logging.StreamHandler()]
    )

# ===================== ConfigWrapper =====================
class ConfigWrapper(dict):
    def __init__(self, raw_dict):
        super().__init__(raw_dict)
        self.defaults = {
            'd_model': 768, 'embed_dim': 768, 'num_heads': 8, 'batch_size': 32,
            'init_lr': 0.005, 'weight_decay': 5e-4, 'min_lr': 0, 'func_epoch': 5,
            'dataset': 'cifar100', 'shuffle': True, 'seed': 1993,
            'init_cls': 10, 'increment': 10, 'model_name': 'sema'
        }

    def __getattr__(self, item):
        val = self[item] if item in self else self.defaults.get(item)
        if item == 'exp_threshold':
            return float(val)
        return val

    def __setattr__(self, key, value):
        if key == 'defaults':
            super().__setattr__(key, value)
        else:
            self[key] = value

# ===================== 主函数 =====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join(BASE_DIR, 'exps/sema_cifar.json'))
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = ConfigWrapper(json.load(f))

    setup_logging(args.config)

    # 数据、模型
    data_manager = DataManager(config.dataset, config.shuffle, config.seed, config.init_cls, config.increment)
    model = get_model(config.model_name, config)

    # 训练循环
    for task in range(data_manager.nb_tasks):
        logging.info(f"===== 开始任务 {task} =====")
        model.incremental_train(data_manager)
        model.after_task()
        logging.info(f"===== 任务 {task} 完成 =====")

if __name__ == '__main__':
    main()