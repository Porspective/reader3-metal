"""Reader 3 stem adapted from Claude round 139. The 2D kernels preserve depth interactions."""
import torch
from torch.nn import functional as F

def _unet(v, w):

    def conv(v, k, op=F.conv2d, stride=1):
        weight = w[k + '.weight']
        bias = w.get(k + '.bias')
        return op(v, weight, bias, stride, 0 if op == F.conv_transpose2d else weight.shape[-1] // 2)

    def norm(v, k):
        return F.instance_norm(v, weight=w[k + '.weight'], bias=w[k + '.bias'], use_input_stats=True, eps=1e-05)

    def act(v):
        return F.leaky_relu(v, negative_slope=0.01)

    def block(v, k, stride=1):
        return norm(conv(v, k + '.conv', stride=stride), k + '.norm')
    enc = 'network.shared_encoder.'
    v = act(block(v, enc + 'stem.convs.0'))
    skips = []
    for i in range(6):
        stage = enc + 'stages.' + str(i) + '.blocks.'
        count = sum((k.startswith(stage) and k.endswith('.conv1.conv.weight') for k in w))
        for j in range(count):
            name = stage + str(j)
            stride = 2 if i and j == 0 else 1
            residual = F.avg_pool2d(v, 2) if stride == 2 else v
            if name + '.skip.1.conv.weight' in w:
                residual = block(residual, name + '.skip.1')
            v = act(block(act(block(v, name + '.conv1', stride)), name + '.conv2') + residual)
        skips.append(v)
    for i in range(5):
        d = 'network.shared_decoder.'
        v = conv(v, d + 'transpconvs.' + str(i), F.conv_transpose2d, 2)
        v = act(block(torch.cat([v, skips[-i - 2]], 1), d + f'stages.{i}.convs.0'))
    return conv(v, 'network.task_heads.ink')[:, 0].sigmoid()

def prep_v3(w):
    W0 = w['depth_fusion.features.0.weight']
    W3 = w['depth_fusion.features.3.weight']
    return dict(c0=W0[:, 0].contiguous(), taps=[W3[:, :, k].contiguous() for k in range(3)], att=w['depth_fusion.attention_logits.weight'][:, :, 0].contiguous(), net={k: v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v for k, v in w.items() if not k.startswith('depth_fusion')})

def stem_v3(u, w, s):
    if u.ndim != 3 or u.shape[0] != 17 or u.dtype != torch.float16:
        raise ValueError('expected one 17-plane FP16 stack')
    D = u.shape[0]
    pre = 'depth_fusion.features.'

    def norm_act(x, i):
        v, m = torch.var_mean(x.float(), dim=(0, 2, 3), unbiased=False)
        sc = w[pre + str(i) + '.weight'].float() * (v + 1e-05).rsqrt()
        sh = w[pre + str(i) + '.bias'].float() - m * sc
        return F.leaky_relu(x * sc.half()[None, :, None, None] + sh.half()[None, :, None, None], 0.01)
    up = F.pad(u, (0, 0, 0, 0, 1, 1))
    x = norm_act(F.conv2d(torch.stack([up[i:i + D] for i in range(3)], 1), s['c0'], None, 1, 1), 1)
    o = F.conv2d(x, s['taps'][1], None, 1, 1)
    o[1:] += F.conv2d(x[:-1], s['taps'][0], None, 1, 1)
    o[:-1] += F.conv2d(x[1:], s['taps'][2], None, 1, 1)
    x = norm_act(o, 4)
    a = F.conv2d(x, s['att'], w['depth_fusion.attention_logits.bias']).softmax(0)
    return torch.cat(((a * x).sum(0, keepdim=True), x.amax(0, keepdim=True)), 1)

def model_v3(u, w, s):
    """u: (D,H,W) normalized stack on device -> (1,H,W) probabilities. Single field only. U-Net uses instance normalization."""
    return _unet(stem_v3(u, w, s), s['net'])
