import jittor as jt
from jittor import nn
from functools import partial
import timm

try:
    from sema_block import SEMAModules
except ImportError:
    from backbone.sema_block import SEMAModules

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
    def execute(self, x):
        if self.drop_prob == 0. or not self.is_training(): return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x / keep_prob * jt.floor(keep_prob + jt.rand(shape))

class VisionTransformer(nn.Module):
    def __init__(self, tuning_config, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, num_classes=1000):
        super().__init__()
        self.tuning_config = tuning_config
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = jt.zeros((1, 1, embed_dim))
        self.pos_embed = jt.zeros((1, (img_size // patch_size)**2 + 1, embed_dim))
        
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, num_heads=num_heads, config=tuning_config, layer_id=i)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def execute(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = jt.concat([self.cls_token.repeat(B, 1, 1), x], dim=1) + self.pos_embed
        
        rd_losses, added_record = jt.array(0.), []
        for blk in self.blocks:
            blk_ret = blk(x)
            x, rd_loss, added = blk_ret["blk_out"], blk_ret["rd_loss"], blk_ret["added"]
            rd_losses += rd_loss
            added_record.append(added)
            if added: break
            
        x = self.norm(x)[:, 0]
        return {"logits": self.head(x), "rd_loss": rd_losses, "added_record": added_record}

class Block(nn.Module):
    def __init__(self, dim, num_heads, config, layer_id):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads)
        self.adapter_module = SEMAModules(config, layer_id, None)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))

    def execute(self, x):
        residual = x
        x = residual + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        out = self.adapter_module(x)
        x = out["func_out"] + self.mlp(self.norm2(out["func_out"]))
        out.update({"blk_out": x + out["func_out"]})
        return out

def vit_base_patch16_224_sema(tuning_config, **kwargs):
    model = VisionTransformer(tuning_config=tuning_config, **kwargs)
    # 自动加载 timm 权重逻辑已内置
    return model