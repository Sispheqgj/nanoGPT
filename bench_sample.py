import os
import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
out_dir = 'out' # 你的模型存放路径
# start = "FILE:long_context_test.txt" # 建议准备一个长文本文件作为输入
start = 'FILE:short_test.txt'
num_samples = 1 
max_new_tokens = 500 # 让它续写 500 个词
temperature = 0.8 # 越大越有创造力
device = 'cuda' # 使用 GPU
# -----------------------------------------------------------------------------

checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
gptconf = GPTConfig(**checkpoint['model_args'])
model = GPT(gptconf)
state_dict = checkpoint['model']
from collections import OrderedDict
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    name = k[10:] if k.startswith('_orig_mod.') else k # 移除前 10 个字符 "_orig_mod."
    new_state_dict[name] = v

# 现在加载这个“洗干净”后的权重
model.load_state_dict(new_state_dict)
model.to(device)
model.eval()

# 加载数据编码（如果你用的是 gpt2 default 词表）
import tiktoken
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode_ordinary(s)
decode = lambda l: enc.decode(l)

# 准备测试输入
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start_text = f.read()

x = torch.tensor(encode(start_text), dtype=torch.long, device=device)[None, ...]

# 开始“压力”生成
with torch.no_grad():
    for k in range(num_samples):
        y = model.generate(x, max_new_tokens, temperature=temperature)
        print('--------------- 续写结果 ---------------')
        print(decode(y[0].tolist()))
        print('---------------------------------------')