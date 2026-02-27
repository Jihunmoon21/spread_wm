import os
import time
import uuid

import torch

from planning.baselines.replay_buffer import ReplayBuffer
from planning.online import OnlineLora
from utils import move_to_device


class OnlineLoraReplay(OnlineLora):
    """
    LoRA + Replay baseline.
    total_loss = current_loss + replay_beta * replay_loss
    """

    def __init__(self, workspace):
        super().__init__(workspace)
        replay_cfg = self.cfg.get("replay", {}) or {}

        self.replay_beta = float(replay_cfg.get("beta", 0.5))
        self.sample_batch_size = int(replay_cfg.get("sample_batch_size", 2))
        self.sample_prev_tasks_only = bool(replay_cfg.get("sample_prev_tasks_only", True))
        self.store_every_n_updates = max(1, int(replay_cfg.get("store_every_n_updates", 1)))
        self.state_io_dir = os.path.abspath(
            replay_cfg.get("state_io_dir", "./lora_cache/replay_state")
        )
        os.makedirs(self.state_io_dir, exist_ok=True)

        self.replay_buffer = ReplayBuffer(
            max_rollouts=replay_cfg.get("buffer_max_rollouts", 512),
            max_memory_mb=replay_cfg.get("max_memory_mb", 5000),
        )

        self._num_updates = 0
        self.last_replay_sampled_items = 0
        self.last_replay_loss = None

        print(
            "INFO: Replay baseline enabled "
            f"(beta={self.replay_beta}, sample_batch_size={self.sample_batch_size}, "
            f"store_every_n_updates={self.store_every_n_updates}, "
            f"sample_prev_tasks_only={self.sample_prev_tasks_only})"
        )

    def _named_trainable_params(self):
        return [(n, p) for n, p in self.wm.named_parameters() if p.requires_grad]

    def update(self, trans_obs_0, actions, e_obses):
        super().update(trans_obs_0, actions, e_obses)
        self._num_updates += 1

        if self._num_updates % self.store_every_n_updates == 0:
            current_task_id = getattr(self.workspace, "current_task_id", None)
            self.replay_buffer.add(
                trans_obs_0=trans_obs_0,
                actions=actions,
                e_obses=e_obses,
                task_id=current_task_id,
            )

    def _perform_training_step(self, trans_obs_0, actions, e_obses):
        try:
            print("--- Starting LoRA+Replay Online Learning ---")

            # Current batch loss
            cur_rollout_start = time.time()
            i_z_obses_pred, _ = self.wm.rollout(obs_0=trans_obs_0, act=actions)
            cur_rollout_time = time.time() - cur_rollout_start

            cur_encode_start = time.time()
            with torch.no_grad():
                trans_obs_gt = self.workspace.data_preprocessor.transform_obs(e_obses)
                trans_obs_gt = move_to_device(trans_obs_gt, self.device)
                i_z_obses_gt = self.wm.encode_obs(trans_obs_gt)
            cur_encode_time = time.time() - cur_encode_start

            frameskip = self.workspace.frameskip
            gt_proprio_resampled = i_z_obses_gt["proprio"][:, ::frameskip, :].detach()
            gt_visual_resampled = i_z_obses_gt["visual"][:, ::frameskip, :, :].detach()

            proprio_loss = self.loss_fn(i_z_obses_pred["proprio"], gt_proprio_resampled)
            visual_loss = self.loss_fn(i_z_obses_pred["visual"], gt_visual_resampled)
            current_loss = (
                self.visual_loss_weight * visual_loss
                + self.proprio_loss_weight * proprio_loss
            )

            replay_loss = None
            self.last_replay_sampled_items = 0
            self.last_replay_loss = None

            # Replay loss
            current_task_id = getattr(self.workspace, "current_task_id", None)
            sample = self.replay_buffer.sample(
                batch_size=self.sample_batch_size,
                current_task_id=current_task_id,
                prev_tasks_only=self.sample_prev_tasks_only,
            )
            replay_rollout_time = 0.0
            replay_encode_time = 0.0

            if sample is not None:
                self.last_replay_sampled_items = int(sample.get("sampled_items", 0))
                replay_trans_obs_0 = move_to_device(sample["trans_obs_0"], self.device)
                replay_actions = move_to_device(sample["actions"], self.device)
                replay_e_obses = sample["e_obses"]

                replay_rollout_start = time.time()
                replay_pred, _ = self.wm.rollout(obs_0=replay_trans_obs_0, act=replay_actions)
                replay_rollout_time = time.time() - replay_rollout_start

                replay_encode_start = time.time()
                with torch.no_grad():
                    replay_obs_gt = self.workspace.data_preprocessor.transform_obs(replay_e_obses)
                    replay_obs_gt = move_to_device(replay_obs_gt, self.device)
                    replay_gt = self.wm.encode_obs(replay_obs_gt)
                replay_encode_time = time.time() - replay_encode_start

                replay_gt_proprio = replay_gt["proprio"][:, ::frameskip, :].detach()
                replay_gt_visual = replay_gt["visual"][:, ::frameskip, :, :].detach()
                replay_proprio_loss = self.loss_fn(replay_pred["proprio"], replay_gt_proprio)
                replay_visual_loss = self.loss_fn(replay_pred["visual"], replay_gt_visual)
                replay_loss = (
                    self.visual_loss_weight * replay_visual_loss
                    + self.proprio_loss_weight * replay_proprio_loss
                )
                self.last_replay_loss = float(replay_loss.item())

            total_loss = current_loss
            if replay_loss is not None:
                total_loss = total_loss + self.replay_beta * replay_loss

            # Backward/update
            backward_start = time.time()
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            backward_time = time.time() - backward_start

            print(
                "LoRA+Replay losses - "
                f"Visual: {visual_loss.item():.6f}, Proprio: {proprio_loss.item():.6f}, "
                f"Current: {current_loss.item():.6f}, Replay: "
                f"{self.last_replay_loss if self.last_replay_loss is not None else 'N/A'}, "
                f"Total: {total_loss.item():.6f}"
            )
            print(
                "LoRA+Replay timing - "
                f"Current(Rollout/Encode): {cur_rollout_time:.4f}s/{cur_encode_time:.4f}s, "
                f"Replay(Rollout/Encode): {replay_rollout_time:.4f}s/{replay_encode_time:.4f}s, "
                f"Backward: {backward_time:.4f}s"
            )

            loss_value = total_loss.item()
            self.last_visual_loss = visual_loss.item()
            self.last_proprio_loss = proprio_loss.item()
            self.last_loss = loss_value

            planner_iter = None
            if getattr(self.workspace, "planner", None) is not None:
                planner_iter = getattr(self.workspace.planner, "iter", None)
            if (
                getattr(self.workspace, "is_training_mode", True)
                and planner_iter == 1
                and getattr(self.workspace, "forward_transfer_metrics", None) is None
            ):
                self.workspace.forward_transfer_metrics = {
                    "total_loss": loss_value,
                    "visual_loss": self.last_visual_loss,
                    "proprio_loss": self.last_proprio_loss,
                    "iteration": planner_iter,
                }

            return loss_value
        except Exception as e:
            print(f"Error during LoRA+Replay training step: {e}")
            return None
        finally:
            if "i_z_obses_pred" in locals():
                del i_z_obses_pred
            if "i_z_obses_gt" in locals():
                del i_z_obses_gt
            if "total_loss" in locals():
                del total_loss
            torch.cuda.empty_cache()
            print("--- LoRA+Replay Online Update Complete ---")

    def get_replay_stats(self):
        stats = self.replay_buffer.get_stats()
        stats.update(
            {
                "sampled_items": int(self.last_replay_sampled_items),
                "replay_loss": self.last_replay_loss,
            }
        )
        return stats

    def on_task_end(self):
        stats = self.get_replay_stats()
        print(
            "LoRA+Replay task end summary: "
            f"buffer_items={stats['buffer_items']}, "
            f"buffer_memory_mb={stats['buffer_memory_mb']:.2f}, "
            f"last_sampled_items={stats['sampled_items']}"
        )

    def export_state(self):
        trainable_state = {}
        for name, param in self._named_trainable_params():
            trainable_state[name] = param.detach().cpu().clone()

        payload = {
            "trainable_state": trainable_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "adaptation_times": list(self.adaptation_times),
            "last_loss": self.last_loss,
            "last_visual_loss": self.last_visual_loss,
            "last_proprio_loss": self.last_proprio_loss,
            "last_replay_sampled_items": self.last_replay_sampled_items,
            "last_replay_loss": self.last_replay_loss,
            "num_updates": self._num_updates,
            "replay_buffer": self.replay_buffer.export_state(),
        }

        task_id = getattr(self.workspace, "current_task_id", "unknown")
        state_path = os.path.join(
            self.state_io_dir,
            f"replay_state_task{task_id}_{uuid.uuid4().hex[:8]}.pt",
        )
        torch.save(payload, state_path)
        return {
            "state_path": state_path,
            "replay_stats": self.get_replay_stats(),
        }

    def import_state(self, state):
        if not state:
            return

        loaded = state
        if isinstance(state, dict) and state.get("state_path"):
            state_path = state["state_path"]
            if not os.path.exists(state_path):
                print(f"⚠️  Replay state path missing: {state_path}")
                return
            loaded = torch.load(state_path, map_location="cpu", weights_only=False)

        trainable_state = loaded.get("trainable_state", {}) or {}
        for name, param in self._named_trainable_params():
            src = trainable_state.get(name, None)
            if src is None:
                continue
            param.data.copy_(src.to(device=param.device, dtype=param.dtype))

        optimizer_state = loaded.get("optimizer_state_dict")
        if optimizer_state is not None:
            try:
                self.optimizer.load_state_dict(optimizer_state)
            except Exception as e:
                print(f"⚠️  Failed to load replay optimizer state: {e}")

        self.adaptation_times = list(loaded.get("adaptation_times", []))
        self.last_loss = loaded.get("last_loss")
        self.last_visual_loss = loaded.get("last_visual_loss")
        self.last_proprio_loss = loaded.get("last_proprio_loss")
        self.last_replay_sampled_items = int(loaded.get("last_replay_sampled_items", 0))
        self.last_replay_loss = loaded.get("last_replay_loss")
        self._num_updates = int(loaded.get("num_updates", 0))
        self.replay_buffer.import_state(loaded.get("replay_buffer", {}))
