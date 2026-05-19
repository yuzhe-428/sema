import jittor as jt
from jittor import nn

try:
    from backbone.vit_sema import vit_base_patch16_224_sema
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from backbone.vit_sema import vit_base_patch16_224_sema

class SEMAVitNet(nn.Module):
    def __init__(self, args, pretrained=True):
        super(SEMAVitNet, self).__init__()
        self.backbone = vit_base_patch16_224_sema(tuning_config=args)
        self.fc = None
        self.out_dim = 768 

    def execute(self, x):
        out = self.backbone.forward_features(x)
        features = out["features"]
        
        if self.fc is not None:
            logits = self.fc(features)
        else:
            logits = features
            
        out.update({"logits": logits})
        return out