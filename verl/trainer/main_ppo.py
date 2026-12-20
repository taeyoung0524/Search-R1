# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import re
import numpy as np

from verl.utils.reward_score import qa_gate
from verl.trainer.ppo import rollout_dump

QA_DATA_SOURCES = ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']


def _close_tag_token_index(decode, ids, target_count, lo=0):
    """응답 토큰 ids 에서 target_count 번째 검색 닫는 태그(</search>, </search_hyde>)를
    완성하는 토큰의 위치를 찾는다. 앞부분만 디코딩해서 이진 탐색한다.
    닫는 태그는 ASCII 라서 앞부분을 늘릴수록 개수가 줄지 않는다."""
    def count(k):
        return len(qa_gate.CLOSE_SEARCH_RE.findall(decode(ids[:k])))
    l, h = lo + 1, len(ids)
    if h < l or count(h) < target_count:
        return None
    while l < h:
        m = (l + h) // 2
        if count(m) >= target_count:
            h = m
        else:
            l = m + 1
    return l - 1


class RewardManager():
    """게이트형 턴 단위 보상 매니저.

    - 응답 부분만 디코딩해서 채점한다 (프롬프트 예시 태그를 읽지 않도록)
    - 결과 보상은 마지막 응답 토큰에, 검색 비용은 각 </search> (또는 </search_hyde>) 토큰에 넣는다
    - 변형은 reward_cfg.variant 로 고른다: A, B, C, cgate, bgate, dgate
    """

    def __init__(self, tokenizer, num_examine, reward_cfg=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.cfg = qa_gate.RewardConfig(**(reward_cfg or {}))
        self.last_stats = {}
        self.last_records = []   # 문항당 한 줄 (rollout dump, 세부 지표용)

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    # 보상을 실제로 매기는 곳
    def __call__(self, data: DataProto):
        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        responses, ground_truths, response_ids_list, valid_lengths = [], [], [], []
        data_sources, prompt_texts, row_indices, extra_indices = [], [], [], []
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            data_source = data_item.non_tensor_batch['data_source']
            if data_source not in QA_DATA_SOURCES:
                raise NotImplementedError(data_source)

            prompt_length = data_item.batch['prompts'].shape[-1]
            valid_response_length = int(data_item.batch['attention_mask'][prompt_length:].sum())
            valid_response_ids = data_item.batch['responses'][:valid_response_length].tolist()

            responses.append(self._decode(valid_response_ids))  # 응답 부분만
            ground_truths.append(data_item.non_tensor_batch['reward_model']['ground_truth'])
            response_ids_list.append(valid_response_ids)
            valid_lengths.append(valid_response_length)

            # 덤프용: 프롬프트(왼쪽 패딩 제외, 특수 토큰 유지 -> "Question:" 뒤를 <|im_end|> 앞에서 자름)
            prompt_ids = data_item.batch['prompts']
            prompt_mask = data_item.batch['attention_mask'][:prompt_length].bool()
            prompt_texts.append(self.tokenizer.decode(prompt_ids[prompt_mask].tolist(), skip_special_tokens=False))
            data_sources.append(data_source)
            row_indices.append(data_item.non_tensor_batch.get('row_index'))
            extra = data_item.non_tensor_batch.get('extra_info')
            extra_indices.append(extra.get('index') if isinstance(extra, dict) else data_item.non_tensor_batch.get('index'))

        group_ids = None
        if 'uid' in data.non_tensor_batch:
            group_ids = list(data.non_tensor_batch['uid'])

        results = qa_gate.score_batch(responses, ground_truths, group_ids, self.cfg)

        for i, res in enumerate(results):
            last = valid_lengths[i] - 1
            if last < 0:
                continue
            reward_tensor[i, last] += res.outcome
            lo = 0
            for s in res.parsed.searches:
                if s.cost == 0.0:
                    continue
                pos = _close_tag_token_index(self._decode, response_ids_list[i], s.close_count, lo)
                if pos is None:   # 위치를 못 찾으면 총점이 같도록 마지막 토큰에 넣는다
                    pos = last
                else:
                    lo = pos
                reward_tensor[i, pos] += s.cost

        self.last_records = [
            rollout_dump.make_record(res, responses[i], data_sources[i], ground_truths[i], prompt_texts[i],
                                     row_index=None if row_indices[i] is None else int(row_indices[i]),
                                     extra_index=extra_indices[i])
            for i, res in enumerate(results)
        ]
        self.last_stats = qa_gate.summarize(results)
        self.last_stats.update(rollout_dump.detail_metrics(self.last_records))

        for i in range(min(self.num_examine, len(results))):
            r = results[i]
            print(f"[reward/{self.cfg.variant}] F={r.parsed.format_ok} EM={r.em} N={r.parsed.n} "
                  f"N_dup={r.parsed.n_dup} n*={r.n_star} outcome={r.outcome:.3f} "
                  f"turn={[round(c, 3) for c in r.turn_costs]} total={r.total:.3f}")
            print(responses[i])

        return reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}})

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_cfg = OmegaConf.to_container(config.reward_cfg, resolve=True) if 'reward_cfg' in config else {}
    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0, reward_cfg=reward_cfg)

    # Note that we always use function-based RM for validation
    # 검증은 모든 변형을 같은 기준(EM)으로 비교한다
    val_cfg = dict(reward_cfg, variant='A')
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1, reward_cfg=val_cfg)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
