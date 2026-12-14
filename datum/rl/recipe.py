"""Launch settings and the fixed cycle of LIBERO starts used by Datum."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..sources import SOURCES

HERE = Path(__file__).parent
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ENVIRONMENT = "pear.envs.libero.env.LiberoEnv"
PROMPT, RESPONSE = 28672, 49152
MAX_LENGTH = PROMPT + RESPONSE
TRAIN_GPUS = 2
SEQUENCE_PARALLEL = 2
EXTERNAL_MODULES = "pear.rollout.server,pear.models.qwen3_5.tool_parser"


def starts():
    """Each line visits the 40 tasks once. Digits encode suite, task and two-digit trial."""
    rows = []
    seen = set()
    tasks = {(s, t) for s in range(4) for t in range(10)}
    for line in (HERE / "starts.txt").read_text().splitlines():
        group = set()
        for code in line.split():
            if len(code) != 4 or not code.isdecimal():
                raise ValueError(f"Invalid start {code}")
            suite, task, trial = int(code[0]), int(code[1]), int(code[2:])
            if (suite, task) not in tasks or trial >= 50 or code in seen:
                raise ValueError(f"Unknown or repeated start {code}")
            group.add((suite, task))
            seen.add(code)
            rows.append({"suite": [SUITES[suite]], "task_id": [task], "trial_id": [trial]})
        if group != tasks or len(line.split()) != 40:
            raise ValueError("A cycle must visit each of the 40 tasks once")
    if len(rows) != 2000:
        raise ValueError("The recipe requires all 2,000 starts")
    return {"env_class": ENVIRONMENT, "data_source": "suite", "env": rows}


def revision():
    digest = hashlib.sha256(SOURCES["pear"][1].encode())
    for name in ("pear.patch", "starts.txt", "../libero_prompt.txt", "recipe.py"):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Recipe:
    smoke: bool = False

    @property
    def groups(self):
        return 2 if self.smoke else 16

    @property
    def rollouts(self):
        return 4 if self.smoke else 8

    @property
    def sessions(self):
        return 2 if self.smoke else 8

    @property
    def interval(self):
        return 1 if self.smoke else 10

    @property
    def steps(self):
        return 2 if self.smoke else 40

    def describe(self):
        return {
            "recipe": "smoke" if self.smoke else "paper",
            "starts": len(starts()["env"]),
            "reward": "LIBERO task success (0 or 1)",
            "observation": "current state and two camera views",
            "optimizer_updates": self.steps,
            "mixed_groups_per_update": self.groups,
            "episodes_per_group": self.rollouts,
            "learning_rate": 1e-6,
            "trainer_gpus": TRAIN_GPUS,
            "rollout_gpus": 6,
            "concurrent_sessions": 6 * self.sessions,
            "checkpoint_interval": self.interval,
            "export_steps": list(range(self.interval, self.steps + 1, self.interval)),
            "pear_revision": SOURCES["pear"][1],
            "recipe_sha256": revision(),
        }


def overrides(recipe, work, model, run, stamp, steps):
    """Hydra overrides shared by the short systems test and the paper run."""
    root = work / "pear"
    episodes = run / "episodes.json"
    env = "+ray_kwargs.ray_init.runtime_env.env_vars"
    modules = f"{root}/pear/utils/sitecustomize:{root}:{root}/3rdparty/verl/src"
    limit = MAX_LENGTH // SEQUENCE_PARALLEL
    args = [
        f"data.train_files=[{episodes}]",
        f"data.val_files=[{episodes}]",
        f"data.max_prompt_length={PROMPT}",
        f"data.max_response_length={RESPONSE}",
        f"data.train_batch_size={recipe.groups}",
        "+qwen3_5=config",
        f"actor_rollout_ref.model.path={model}",
        "actor_rollout_ref.model.trust_remote_code=True",
        "+actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2",
        "+data.apply_chat_template_kwargs.enable_thinking=true",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.kernels=null",
        "+actor_rollout_ref.rollout.custom.lmcache={enable: false}",
        "actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85",
        "actor_rollout_ref.model.gradient_checkpointing_retain_attention=false",
        "actor_rollout_ref.model.use_liger=true",
        "actor_rollout_ref.model.enable_activation_offload=True",
        "actor_rollout_ref.actor.fsdp_config.use_gpu_backend=false",
        f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={SEQUENCE_PARALLEL}",
        f"actor_rollout_ref.actor.fsdp_config.fsdp_size={TRAIN_GPUS}",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={limit}",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={limit}",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=True",
        "+transfer_queue.backend.SimpleStorage.required_node_resource=trainer",
        "actor_rollout_ref.rollout.nnodes=1",
        "actor_rollout_ref.rollout.n_gpus_per_node=6",
        f"actor_rollout_ref.rollout.n={recipe.rollouts}",
        f"actor_rollout_ref.rollout.max_model_len={MAX_LENGTH}",
        f"+actor_rollout_ref.rollout.limit_images={MAX_LENGTH // 256}",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={root}/pear/envs/libero/configs/datum.yaml",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={recipe.groups}",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        f"run_dir={run}",
        f"trainer.n_gpus_per_node={TRAIN_GPUS}",
        "trainer.nnodes=1",
        f"trainer.validation_data_dir={run}/val_dumps",
        f"trainer.total_training_steps={steps}",
        "trainer.total_epochs=100",
        'trainer.logger=["console","file","tensorboard"]',
        f"trainer.experiment_name={run.name}",
        f"trainer.default_local_dir={run}/ckpt",
        f"hydra.run.dir={run}/hydra/{stamp}",
        f"run_sizes.sessions_per_replica={recipe.sessions}",
        f"trainer.save_freq={recipe.interval}",
        f"trainer.max_actor_ckpt_to_keep={2 if recipe.smoke else 3}",
        f"{env}.VERL_USE_EXTERNAL_MODULES='{EXTERNAL_MODULES}'",
        f"{env}.PYTHONPATH='{modules}'",
        f"{env}.VERL_FILE_LOGGER_PATH={run}/metrics_{stamp}.jsonl",
        f"{env}.LIBERO_CONFIG_PATH={work}/envs/libero/etc/libero",
        f"{env}.LIBERO_PYTHON={work}/envs/libero/bin/python",
        f"{env}.LIBERO_MESA_DIR={work}/envs/mesa",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={root}/pear/agent_loop/datum.yaml",
        "+datum_markov={enable: true}",
        "data.shuffle=False",
    ]
    return args


def write_configs(root: Path):
    """Use exactly the control manual that the supervised agent sees."""
    env = root / "pear/envs"
    template = (env / "system_prompt.md").read_text()
    prompt = (HERE.parent / "libero_prompt.txt").read_text()
    manual = prompt.split("## ENVIRONMENT\n\n", 1)[1].split("\n\n## TASK", 1)[0]
    if template.replace("{environment}", f"## ENVIRONMENT\n\n{manual}\n\n") != prompt:
        raise ValueError("PEAR and Datum prompt templates differ")
    (env / "libero/environment_prompt.md").write_text(manual + "\n")
    tool = {
        "class_name": "pear.envs.tool.EnvironmentTool",
        "config": {
            "type": "native",
            "env_class": ENVIRONMENT,
            "response_budget": RESPONSE,
            "turn_cap": 2048,
            "action_tokens": 1024,
            "log_dir": "${oc.env:PEAR_LOG_DIR}",
        },
    }
    loop = [{"name": "pear_agent", "_target_": "pear.agent_loop.markov_loop.MarkovAgentLoop"}]
    for path, data in [
        (env / "libero/configs/datum.yaml", {"tools": [tool]}),
        (root / "pear/agent_loop/datum.yaml", loop),
    ]:
        path.write_text(json.dumps(data, indent=2) + "\n")
