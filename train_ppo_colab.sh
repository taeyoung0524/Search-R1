# Colab (GPU 1장) 용 PPO 학습 스크립트
# 사용 예:
#   REWARD_VARIANT=A STEPS=200 bash train_ppo_colab.sh                                  # 실험 1: search만
#   REWARD_VARIANT=A STEPS=200 DATA_DIR=data/nq_search_hyde bash train_ppo_colab.sh     # 실험 3: search + search_hyde
# 세 실험은 DATA_DIR 만 바꾸고 나머지 설정은 똑같이 둔다.

export CUDA_VISIBLE_DEVICES=0
export DATA_DIR=${DATA_DIR:-data/nq_search}

WAND_PROJECT='Search-R1'

# 보상 변형: A | B | C | cgate | bgate | dgate
export REWARD_VARIANT=${REWARD_VARIANT:-A}

export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}
export CRITIC_MODEL=${CRITIC_MODEL:-Qwen/Qwen2.5-0.5B}

# 실제로 돌릴 스텝 수. lr 워밍업(0.285)이 이 값을 기준으로 계산되므로 꼭 실제 스텝 수와 같게 둔다
export STEPS=${STEPS:-200}

# 검증 문항 수 (96문항은 오차가 커서 500 이상 권장)
export VAL_NUM=${VAL_NUM:-500}

# GPU 메모리에 맞춰 조절: A100 80GB -> 0.6, A100 40GB -> 0.4
export GPU_MEM=${GPU_MEM:-0.4}

DATA_TAG=$(basename $DATA_DIR)
export EXPERIMENT_NAME=${DATA_TAG}-ppo-qwen2.5-3b-it-${REWARD_VARIANT}-${STEPS}step

export VLLM_ATTENTION_BACKEND=XFORMERS # vllm + qwen2-7b with flash_attn has some issues

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_data_num=null \
    data.val_data_num=$VAL_NUM \
    data.train_batch_size=16 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.max_start_length=2048 \
    data.max_obs_length=500 \
    data.shuffle_train_dataloader=True \
    algorithm.adv_estimator=gae \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size=2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.grad_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM \
    actor_rollout_ref.ref.log_prob_micro_batch_size=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.n_agent=1 \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.actor.state_masking=true \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=True \
    critic.optim.lr_warmup_steps_ratio=0.015 \
    critic.model.path=$CRITIC_MODEL \
    critic.model.enable_gradient_checkpointing=true \
    critic.ppo_micro_batch_size=2 \
    critic.model.fsdp_config.param_offload=true \
    critic.model.fsdp_config.grad_offload=true \
    critic.model.fsdp_config.optimizer_offload=true \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.no_think_rl=false \
    trainer.critic_warmup=0 \
    trainer.logger=['wandb'] \
    +trainer.val_only=false \
    +trainer.val_before_train=true \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=50 \
    trainer.project_name=$WAND_PROJECT \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=15 \
    trainer.total_training_steps=$STEPS \
    trainer.default_local_dir=verl_checkpoints/$EXPERIMENT_NAME \
    max_turns=4 \
    reward_cfg.variant=$REWARD_VARIANT \
    retriever.url="http://127.0.0.1:8000/retrieve" \
    retriever.topk=3 \
    2>&1 | tee $EXPERIMENT_NAME.log