"""Move a partially trained checkpoint, with its AdamW state, between keys_values and ms-swift.

A run started in one framework can be continued in the other: the weights and Adam's moments are the same
quantities under different names. Verified for full-parameter SFT through the evicting cache (`lastrec`, `h2o`)
on Qwen3-0.6B and MiniCPM5-2B: 4 steps in one framework followed by 4 in the other end where 8 uninterrupted steps
of the first framework end, as closely as that framework resumes its own checkpoint.

keys_values state directory (what its fine-tuning driver writes):
    lit_model.pth                   {"model": LitGPT state dict}
    training_state_optimizer.pth    {"optimizer": AdamW state dict over `model.parameters()`}
    training_state.pth              {"iter_num": steps done, ...}
ms-swift checkpoint directory (what `swift sft` writes and `--resume_from_checkpoint` reads):
    model.safetensors (or shards), optimizer.pt, scheduler.pt, trainer_state.json, ...

Usage:
    convert_keys_values_checkpoint.py kv2hf KV_STATE HF_TEMPLATE OUT
        OUT becomes an ms-swift checkpoint. HF_TEMPLATE is an ms-swift checkpoint of the same model, optimizer
        settings and step count (run `swift sft` for that many steps on any data); it supplies everything that
        is not a weight or a moment: step counters, scheduler, tokenizer, file layout.
    convert_keys_values_checkpoint.py hf2kv HF_CHECKPOINT LITGPT_DIR OUT
        OUT becomes a keys_values state directory. LITGPT_DIR is the LitGPT checkpoint keys_values started from
        (its `lit_model.pth` gives the parameter names and shapes).
    convert_keys_values_checkpoint.py diff A B BASE
        Distance between two checkpoints of either kind, relative to how far training moved them from BASE (a
        Hugging Face model directory).

What has to match for the continued run to be the same run:
- Embedding tying. keys_values (LitGPT) keeps the output layer and the token embedding as two parameters, also
  for models whose Hugging Face checkpoint ties them (Qwen3, SmolLM2). A keys_values checkpoint of such a model
  has two different matrices after training; load it in ms-swift with `"tie_word_embeddings": false` in
  `config.json`. In the other direction, a tied ms-swift checkpoint becomes two equal matrices that keys_values
  then trains apart.
- Weight decay. keys_values decays every parameter; the Hugging Face trainer exempts normalisation weights and
  biases. With `weight_decay` 0 there is no difference.
- Optimizer and schedule: `--optim adamw_torch`, the same betas and epsilon (ms-swift defaults to
  `adam_beta2 0.95`), and a schedule that gives the same learning rate at every step.
- The data order, and for score policies `--kv_max_chunk_size` left at its SFT default.

Parameter names (LitGPT -> Hugging Face): `transformer.wte` -> `model.embed_tokens`; `transformer.ln_f` ->
`model.norm`; per block `norm_1` / `norm_2` -> `input_layernorm` / `post_attention_layernorm`, `attn.norm_q` /
`attn.norm_k` -> `self_attn.q_norm` / `k_norm`, `attn.proj` -> `self_attn.o_proj`, `mlp.fc_1` / `fc_2` / `proj` ->
`mlp.gate_proj` / `up_proj` / `down_proj`; the rows of `attn.qkv` are those of `q_proj`, `k_proj`, `v_proj`, in
this order. Covers Llama-type models (Llama, MiniCPM5, SmolLM2, Granite) and Qwen3.
"""
import glob
import json
import os
import shutil
import sys
import torch
from safetensors.torch import load_file, save_file

SIMPLE = {
    'norm_1.weight': 'input_layernorm.weight',
    'norm_2.weight': 'post_attention_layernorm.weight',
    'attn.norm_q.weight': 'self_attn.q_norm.weight',
    'attn.norm_k.weight': 'self_attn.k_norm.weight',
    'attn.proj.weight': 'self_attn.o_proj.weight',
    'mlp.fc_1.weight': 'mlp.gate_proj.weight',
    'mlp.fc_2.weight': 'mlp.up_proj.weight',
    'mlp.proj.weight': 'mlp.down_proj.weight',
}
EMBED, HEAD = 'model.embed_tokens.weight', 'lm_head.weight'


def lit_to_hf_names(name):
    """Hugging Face names of one LitGPT parameter (three for the combined qkv weight)."""
    if name == 'transformer.wte.weight':
        return [EMBED]
    if name == 'lm_head.weight':
        return [HEAD]
    if name == 'transformer.ln_f.weight':
        return ['model.norm.weight']
    parts = name.split('.')
    if parts[:2] != ['transformer', 'h']:
        raise KeyError(f'no Hugging Face name for the LitGPT parameter {name}')
    prefix, rest = f'model.layers.{parts[2]}.', '.'.join(parts[3:])
    if rest in SIMPLE:
        return [prefix + SIMPLE[rest]]
    if rest == 'attn.qkv.weight':
        return [prefix + f'self_attn.{p}_proj.weight' for p in 'qkv']
    raise KeyError(f'no Hugging Face name for the LitGPT parameter {name}')


BLOCK_ORDER = ('norm_1.weight', 'attn.qkv.weight', 'attn.proj.weight', 'attn.norm_q.weight', 'attn.norm_k.weight',
               'norm_2.weight', 'mlp.fc_1.weight', 'mlp.fc_2.weight', 'mlp.proj.weight')


def parameter_order(names):
    """LitGPT parameter names in the order of `model.parameters()`, which is the order of the optimizer state.

    A `lit_model.pth` written by LitGPT's conversion script lists its tensors in another order, so the order
    of the file cannot be used.
    """

    def key(name):
        if name == 'lm_head.weight':
            return (0, 0, 0)
        if name == 'transformer.wte.weight':
            return (1, 0, 0)
        if name == 'transformer.ln_f.weight':
            return (3, 0, 0)
        parts = name.split('.')
        rest = '.'.join(parts[3:])
        if parts[:2] != ['transformer', 'h'] or rest not in BLOCK_ORDER:
            raise KeyError(f'no place in the parameter order for the LitGPT parameter {name}')
        return (2, int(parts[2]), BLOCK_ORDER.index(rest))

    return sorted(names, key=key)


def load_hf_weights(directory):
    """All tensors of a Hugging Face checkpoint directory, saved in one file or in shards."""
    weights = {}
    for shard in sorted(glob.glob(os.path.join(directory, 'model*.safetensors'))):
        weights.update(load_file(shard))
    if not weights:
        raise FileNotFoundError(f'no model*.safetensors in {directory}')
    return weights


def hf_optimizer_names(checkpoint_dir):
    """Parameter names in the order of the optimizer state `swift sft` saves: the Hugging Face trainer puts
    the parameters with weight decay first, then the others, each in `named_parameters()` order."""
    from transformers import AutoModelForCausalLM, Trainer
    model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.float32)
    decay = set(Trainer.get_decay_parameter_names(None, model))
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    return [n for n in names if n in decay] + [n for n in names if n not in decay]


def load_lit(path):
    weights = torch.load(os.path.join(path, 'lit_model.pth'), map_location='cpu', weights_only=True)
    return weights.get('model', weights)


def kv_as_hf(state_dir, sizes=None):
    """Weights and Adam moments of a keys_values state under Hugging Face names.

    Args:
        sizes: Rows of `q_proj` and of `k_proj`, to split the combined qkv weight.
    """
    weights = load_lit(state_dir)
    optimizer_path = os.path.join(state_dir, 'training_state_optimizer.pth')
    state = None
    if os.path.exists(optimizer_path):
        state = torch.load(optimizer_path, map_location='cpu', weights_only=True)['optimizer']['state']
    names = parameter_order(weights)
    # keys_values never ties the two embedding matrices. A state with one optimizer entry less than tensors was
    # trained with them tied (one parameter, stored under both names).
    tied = state is not None and len(state) == len(names) - 1
    if tied:
        names.remove('transformer.wte.weight')
    if state is not None and len(state) != len(names):
        raise ValueError(f'{len(state)} optimizer entries for {len(names)} parameters in {state_dir}')

    def split(name, tensor):
        hf_names = lit_to_hf_names(name)
        if len(hf_names) == 1:
            return [(EMBED if tied and hf_names[0] == HEAD else hf_names[0], tensor)]
        if sizes is None:
            raise ValueError('the sizes of q_proj and k_proj are needed to split attn.qkv')
        q_size, kv_size = sizes
        if tensor.shape[0] != q_size + 2 * kv_size:
            raise ValueError(f'{name} has {tensor.shape[0]} rows, expected {q_size} + 2 * {kv_size}')
        return list(zip(hf_names, tensor.split((q_size, kv_size, kv_size), dim=0)))

    hf_weights, hf_moments = {}, {}
    for index, name in enumerate(names):
        for hf_name, tensor in split(name, weights[name]):
            hf_weights[hf_name] = tensor.contiguous()
        if state is None:
            continue
        entry = state[index]
        if entry['exp_avg'].shape != weights[name].shape:
            raise ValueError(f'optimizer entry {index} does not have the shape of {name}')
        first, second = split(name, entry['exp_avg']), split(name, entry['exp_avg_sq'])
        for (hf_name, m), (_, v) in zip(first, second):
            hf_moments[hf_name] = {
                'step': entry['step'].clone(),
                'exp_avg': m.contiguous(),
                'exp_avg_sq': v.contiguous()
            }
    return hf_weights, hf_moments


def qkv_sizes(hf_weights):
    return (hf_weights['model.layers.0.self_attn.q_proj.weight'].shape[0],
            hf_weights['model.layers.0.self_attn.k_proj.weight'].shape[0])


def kv2hf(kv_state, template, out):
    reference = load_hf_weights(template)
    hf_weights, hf_moments = kv_as_hf(kv_state, qkv_sizes(reference))
    if set(reference) != set(hf_weights):
        extra = sorted(set(reference) ^ set(hf_weights))
        hint = ''
        if extra == [HEAD]:
            hint = (' The keys_values state has an output layer of its own; the template must come from a model '
                    'with "tie_word_embeddings": false.')
        raise ValueError(f'the template and the keys_values state differ in {extra[:4]}.{hint}')
    for name, tensor in reference.items():
        if tensor.shape != hf_weights[name].shape:
            raise ValueError(
                f'{name}: {tuple(hf_weights[name].shape)} in keys_values, {tuple(tensor.shape)} in the template')
        hf_weights[name] = hf_weights[name].to(tensor.dtype)
    shutil.copytree(template, out, dirs_exist_ok=True)
    for stale in glob.glob(os.path.join(out, 'model-*.safetensors')) + glob.glob(
            os.path.join(out, 'model.safetensors.index.json')):
        os.remove(stale)  # the converted weights go into one file
    save_file(hf_weights, os.path.join(out, 'model.safetensors'), metadata={'format': 'pt'})
    names = hf_optimizer_names(template)
    optimizer = torch.load(os.path.join(template, 'optimizer.pt'), map_location='cpu', weights_only=True)
    if len(optimizer['state']) != len(names):
        raise ValueError('the optimizer state of the template does not cover all parameters of its model')
    for index, name in enumerate(names):
        old, new = optimizer['state'][index], hf_moments[name]
        if old['exp_avg'].shape != new['exp_avg'].shape:
            raise ValueError(f'optimizer entry {index} of the template does not have the shape of {name}')
        if float(old['step']) != float(new['step']):
            raise ValueError(f"the template is at step {int(old['step'])}, the keys_values state at {int(new['step'])}")
        optimizer['state'][index] = {key: new[key].to(old[key].dtype) for key in old}
    torch.save(optimizer, os.path.join(out, 'optimizer.pt'))
    print(f"wrote {out}: {len(hf_weights)} tensors, optimizer state of {len(names)} parameters at step "
          f"{int(optimizer['state'][0]['step'])}")


def hf2kv(hf_checkpoint, litgpt_dir, out):
    weights = load_lit(litgpt_dir)
    hf_weights = load_hf_weights(hf_checkpoint)
    names = hf_optimizer_names(hf_checkpoint)
    hf_optimizer = torch.load(os.path.join(hf_checkpoint, 'optimizer.pt'), map_location='cpu', weights_only=True)
    moments = {name: hf_optimizer['state'][index] for index, name in enumerate(names)}
    tied = HEAD not in hf_weights
    if tied:
        # One parameter in Hugging Face, two in keys_values: both start from the same matrix and the same moments.
        hf_weights[HEAD], moments[HEAD] = hf_weights[EMBED], moments[EMBED]
        print('the Hugging Face checkpoint ties the output layer to the embedding; keys_values will train two copies')
    state = {}
    for index, name in enumerate(parameter_order(weights)):
        hf_names = lit_to_hf_names(name)
        shape = weights[name].shape
        # The dtype is that of the trained checkpoint; the LitGPT checkpoint only gives names, order and shapes.
        weights[name] = torch.cat([hf_weights[n] for n in hf_names], dim=0)
        if weights[name].shape != shape:
            raise ValueError(f'{name}: {tuple(shape)} in LitGPT, {tuple(weights[name].shape)} from Hugging Face')
        source = [moments[n] for n in hf_names]
        state[index] = {
            'step': source[0]['step'].clone(),
            'exp_avg': torch.cat([s['exp_avg'] for s in source], dim=0).clone(),
            'exp_avg_sq': torch.cat([s['exp_avg_sq'] for s in source], dim=0).clone(),
        }
    group = {k: v for k, v in hf_optimizer['param_groups'][0].items() if k not in ('params', 'initial_lr')}
    decays = {g['weight_decay'] for g in hf_optimizer['param_groups']}
    if len(decays) > 1:
        print(f'warning: the ms-swift run used weight decay {sorted(decays)} for different parameter groups; '
              'keys_values applies one value to every parameter')
    group['params'] = list(range(len(state)))
    os.makedirs(out, exist_ok=True)
    torch.save({'model': weights}, os.path.join(out, 'lit_model.pth'))
    torch.save({'optimizer': {
        'state': state,
        'param_groups': [group]
    }}, os.path.join(out, 'training_state_optimizer.pth'))
    steps = int(state[0]['step'])
    torch.save({'iter_num': torch.tensor(steps, dtype=torch.int64)}, os.path.join(out, 'training_state.pth'))
    print(f'wrote {out}: {len(weights)} LitGPT tensors, optimizer state at step {steps}')


def as_hf(path, sizes):
    if os.path.exists(os.path.join(path, 'lit_model.pth')):
        return kv_as_hf(path, sizes)
    weights = load_hf_weights(path)
    moments = {}
    if os.path.exists(os.path.join(path, 'optimizer.pt')):
        state = torch.load(os.path.join(path, 'optimizer.pt'), map_location='cpu', weights_only=True)['state']
        moments = {name: state[index] for index, name in enumerate(hf_optimizer_names(path))}
    return weights, moments


def diff(a, b, base):
    """How far two checkpoints are apart, relative to how far training moved them from `base`."""
    start = load_hf_weights(base)
    sizes = qkv_sizes(start)
    (wa, ma), (wb, mb) = as_hf(a, sizes), as_hf(b, sizes)
    num = den = dot = na = nb = 0.0
    worst = (0.0, '')
    for name in wa:
        if name not in wb:
            continue
        origin = start[name if name in start else EMBED].double()
        da, db = wa[name].double() - origin, wb[name].double() - origin
        num += (da - db).pow(2).sum().item()
        den += db.pow(2).sum().item()
        dot += (da * db).sum().item()
        na += da.pow(2).sum().item()
        nb += db.pow(2).sum().item()
        worst = max(worst, (((da - db).norm() / db.norm().clamp(min=1e-30)).item(), name))
    result = {
        'update_rel_diff': (num / den)**0.5,
        'update_cosine': dot / (na * nb)**0.5,
        'worst_tensor': worst,
        'max_abs_weight_diff': max((wa[n].double() - wb[n].double()).abs().max().item() for n in wa if n in wb),
    }
    if ma and mb:
        m_num = sum((ma[n]['exp_avg'].double() - mb[n]['exp_avg'].double()).pow(2).sum().item() for n in ma if n in mb)
        m_den = sum(mb[n]['exp_avg'].double().pow(2).sum().item() for n in ma if n in mb)
        result['adam_first_moment_rel_diff'] = (m_num / m_den)**0.5
    return result


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[1] not in ('kv2hf', 'hf2kv', 'diff'):
        sys.exit(__doc__)
    if sys.argv[1] == 'kv2hf':
        kv2hf(*sys.argv[2:])
    elif sys.argv[1] == 'hf2kv':
        hf2kv(*sys.argv[2:])
    else:
        print(json.dumps(diff(*sys.argv[2:])))
