# actor LoRA 도우미
#
# - lora_settings(model_config): actor_rollout_ref.model 의 lora_rank / lora_alpha / target_modules 읽기
# - merge_lora_state_dict(sd, scale): peft 가 씌운 state_dict 를 W + B@A*scale 로 합쳐
#   원래 HF 이름으로 돌려준다. vLLM 에 가중치를 넘길 때와 체크포인트를 저장할 때 쓴다.
#
# 이 파일은 torch 를 import 하지 않는다 (텐서 연산만 쓴다).


def lora_settings(model_config):
    """lora_rank > 0 이면 {'r', 'alpha', 'target_modules'}, 아니면 None (전체 학습)."""
    r = int(model_config.get('lora_rank', 0) or 0)
    if r <= 0:
        return None
    alpha = model_config.get('lora_alpha', None)
    target = model_config.get('target_modules', 'all-linear')
    if not isinstance(target, str):
        target = list(target)   # OmegaConf ListConfig -> list
    return {'r': r, 'alpha': float(alpha if alpha is not None else r), 'target_modules': target}


def _hf_name(key):
    if key.startswith('base_model.model.'):
        key = key[len('base_model.model.'):]
    return key.replace('.base_layer.', '.')


def merge_lora_state_dict(sd, scale, adapter='default'):
    """peft state_dict -> 합친 HF state_dict. LoRA 키가 없으면 sd 를 그대로 돌려준다.

    base 가중치 dtype 을 유지한다 (계산은 fp32). bias 등 LoRA 가 없는 키는 이름만 바꾼다."""
    a_suffix = f'lora_A.{adapter}.weight'
    if not any(k.endswith(a_suffix) for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        if '.lora_A.' in k or '.lora_B.' in k or '.lora_embedding_' in k:
            continue
        if k.endswith('.base_layer.weight'):
            pre = k[:-len('base_layer.weight')]
            a_key, b_key = pre + a_suffix, pre + f'lora_B.{adapter}.weight'
            if a_key in sd:
                a = sd[a_key].float()
                b = sd[b_key].float()
                v = (v.float() + (b @ a).to(v.device) * scale).to(v.dtype)
        out[_hf_name(k)] = v
    return out
