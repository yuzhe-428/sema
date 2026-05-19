import jittor as jt
from jittor import nn
import copy
import logging

try:
    from sema_components import Adapter, AE, Records
except ImportError:
    from backbone.sema_components import Adapter, AE, Records

class AdapterModule(nn.Module):    
    def __init__(self, config, adapter_id, writer):
        super().__init__()
        self.config = config
        self.functional = Adapter(config=self.config, adapter_id=adapter_id, d_model=self.config.d_model, bottleneck=self.config.ffn_num,
                                init_option=self.config.ffn_adapter_init_option)
        layer_id = int(adapter_id.split('.')[0])
        self.not_addition_layer = layer_id < config.adapt_start_layer or layer_id > config.adapt_end_layer
        self.rd = None if self.not_addition_layer else AE(config)
        self.newly_added = True
        self.rd_loss_record = Records(max_len=config.buffer_size)

    def execute(self, x):
        func_out = self.functional(x)
        if self.not_addition_layer:
            return func_out, jt.array([0.]), jt.array([0.])
        rd_loss = self.rd.compute_reconstruction_loss(x)
        z_score = self.get_z_score_deviation(rd_loss)
        if self.is_training(): self.rd_loss_record.add_record(rd_loss.detach())
        return func_out, rd_loss, z_score

    def get_z_score_deviation(self, rd_loss):
        if self.rd_loss_record._curr_len < 3: return jt.zeros_like(rd_loss)
        return jt.abs((rd_loss - self.rd_loss_record.mean) / (self.rd_loss_record.stddev + 1e-8))

class SEMAModules(nn.Module):
    def __init__(self, config, layer_id, writer):
        super().__init__()
        self.adapters = nn.ModuleList()
        self.config, self.layer_id = config, layer_id
        self.detecting_outlier = False
        self.added_for_task = False
        self.add_adapter(initialize=True)
        self.router = nn.Linear(config.d_model, 1)
        self.new_router = None

    def add_adapter(self, initialize=False):
        adapter_id = f"{self.layer_id}.{len(self.adapters)}"
        self.adapters.append(AdapterModule(self.config, adapter_id, None))
        if not initialize: self.new_router = nn.Linear(self.config.d_model, 1)
        self.added_for_task = True

    def execute(self, x):
        if self.layer_id < self.config.adapt_start_layer or self.layer_id > self.config.adapt_end_layer:
            f_out, _, _ = self.adapters[-1](x)
            return {"func_out": f_out, "rd_loss": jt.array([0.]), "added": False}

        func_outs, rd_losses, z_scores = [], [], []
        for adapter in self.adapters:
            f, r, z = adapter(x)
            func_outs.append(f); rd_losses.append(r); z_scores.append(z)

        z_scores_min = jt.stack(z_scores).mean(dim=1).min()
        if z_scores_min > self.config.exp_threshold and not self.added_for_task and self.detecting_outlier:
            self.add_adapter()
            return {"func_out": jt.zeros_like(jt.stack(func_outs)[0]), "rd_loss": jt.array([0.]), "added": True}

        logits = self.router(x.mean(dim=1))
        if self.new_router:
            logits = jt.concat([logits, self.new_router(x.mean(dim=1))], dim=1)
        
        mask = nn.softmax(logits, dim=1)
        func_out = (jt.stack(func_outs) * mask.transpose(0,1).unsqueeze(-1).unsqueeze(-1)).sum(dim=0)
        rd_loss = jt.mean(rd_losses[-1]) if self.adapters[-1].newly_added else jt.array([0.])
        return {"func_out": func_out, "rd_loss": rd_loss, "added": False}

    def freeze_functional(self):
        for adapter in self.adapters:
            adapter.functional.requires_grad = False
        self.router.requires_grad = False

    def freeze_rd(self):
        for adapter in self.adapters:
            if adapter.rd: adapter.rd.requires_grad = False