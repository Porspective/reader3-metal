"""Reader 3 direct inference from the preserved trial 137 implementation."""
import torch
from torch.nn import functional as F

def grid(size, crop, step):
    return list(range(0, size - crop, step)) + [size - crop]

def model(x, w):
    consumed = set()

    def fetch(k):
        consumed.add(k)
        return w[k]

    def conv(v, k, op=F.conv2d, stride=1):
        weight = fetch(k + '.weight')
        bias = fetch(k + '.bias') if k + '.bias' in w else None
        return op(v, weight, bias, stride, 0 if op == F.conv_transpose2d else weight.shape[-1] // 2)

    def norm(v, k):
        return F.instance_norm(v, weight=fetch(k + '.weight'), bias=fetch(k + '.bias'), use_input_stats=True, eps=1e-05)

    def act(v):
        return F.leaky_relu(v, negative_slope=0.01)

    def block(v, k, stride=1):
        return norm(conv(v, k + '.conv', stride=stride), k + '.norm')
    for idx in [0, 3]:
        pre = 'depth_fusion.features.'
        x = act(norm(conv(x, pre + str(idx), F.conv3d), pre + str(idx + 1)))
    a = conv(x, 'depth_fusion.attention_logits', F.conv3d).softmax(2)
    v = torch.cat(((a * x).sum(2), x.amax(2)), 1)
    enc = 'network.shared_encoder.'
    v = act(block(v, enc + 'stem.convs.0'))
    skips = []
    for i in range(6):
        stage = enc + 'stages.' + str(i) + '.blocks.'
        count = sum((k.startswith(stage) and k.endswith('.conv1.conv.weight') for k in w))
        assert count > 0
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
    v = conv(v, 'network.task_heads.ink')
    assert consumed == set(w), set(w) - consumed
    return v[:, 0].sigmoid()
