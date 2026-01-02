import time

out_dir = 'out-shakespeare'
eval_interval = 5
eval_iters = 40
wandb_log = False # feel free to turn on
wandb_project = 'shakespeare'
wandb_run_name = 'ft-' + str(time.time())

dataset = 'shakespeare'
init_from = 'resume' # this is the largest GPT-2 model

# only save checkpoints if the validation loss improves
always_save_checkpoint = False


# 开启 LoRA
use_lora = True
lora_rank = 8
lora_alpha = 16

# 调整学习率
# LoRA 通常需要比全参数微调稍微大一点的学习率，因为参数少
learning_rate = 3e-4 
min_lr = 3e-5


# the number of examples per iter:
# 1 batch_size * 32 grad_accum * 1024 tokens = 32,768 tokens/iter
# shakespeare has 301,966 tokens, so 1 epoch ~= 9.2 iters
batch_size = 2
gradient_accumulation_steps = 32
max_iters = 40

# # finetune at constant LR
# learning_rate = 3e-5
# decay_lr = False
