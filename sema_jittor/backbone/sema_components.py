import jittor as jt
from jittor import nn

class Attention(nn.Module):
    def __init__(self, dim, num_heads=None, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        # 终极防御：如果外界把整个 ConfigWrapper 当成数字传进来，强制剥离出数字 768
        if hasattr(dim, 'd_model') and dim.d_model is not None:
            dim = dim.d_model
        elif isinstance(dim, dict):
            dim = dim.get('d_model', dim.get('embed_dim', 768))
        
        dim = int(dim) if dim is not None else 768
        num_heads = int(num_heads) if num_heads is not None else 8
        
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def execute(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        if hasattr(in_features, 'd_model') and in_features.d_model is not None:
            in_features = in_features.d_model
        elif isinstance(in_features, dict):
            in_features = in_features.get('d_model', 768)
        in_features = int(in_features)

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def execute(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def execute(self, x):
        if self.drop_prob == 0. or not self.is_training():
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + jt.rand(shape)
        random_tensor = random_tensor.floor()
        return x / keep_prob * random_tensor

class Adapter(nn.Module):
    def __init__(self, d_model=768, bottleneck=64, dropout=0.0, **kwargs):
        super().__init__()
        if hasattr(d_model, 'd_model') and d_model.d_model is not None:
            d_model = d_model.d_model
        elif isinstance(d_model, dict):
            d_model = d_model.get('d_model', 768)
        dim = int(d_model) if d_model is not None else 768
        
        self.down_proj = nn.Linear(dim, bottleneck)
        self.non_linear_func = nn.GELU()
        self.up_proj = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        
    def execute(self, x):
        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = self.dropout(down)
        up = self.up_proj(down)
        return x + up

class AE(nn.Module):
    def __init__(self, d_model=768, bottleneck=64, **kwargs):
        super().__init__()
        if hasattr(d_model, 'd_model') and d_model.d_model is not None:
            d_model = d_model.d_model
        elif isinstance(d_model, dict):
            d_model = d_model.get('d_model', 768)
        dim = int(d_model) if d_model is not None else 768

        self.encoder = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.decoder = nn.Linear(bottleneck, dim)

    def execute(self, x):
        x = self.encoder(x)
        x = self.act(x)
        x = self.decoder(x)
        return x

class Records(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.records = []

    def execute(self, x=None):
        return x