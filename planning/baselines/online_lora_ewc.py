import time

import torch

from planning.online import OnlineLora
from utils import move_to_device


class OnlineLoraEWC(OnlineLora):
    """
    LoRA + EWC baseline.
    - Preserves previous-task knowledge via Fisher-weighted quadratic penalty.
    - Intended as a forgetting-resistant but transfer-constrained baseline.
    """

    def __init__(self, workspace):
        super().__init__(workspace)
        ewc_cfg = self.cfg.get("ewc", {}) or {}
        self.ewc_lambda = float(ewc_cfg.get("lambda", 1e-2))
        self.fisher_decay = float(ewc_cfg.get("fisher_decay", 0.9))
        self.min_fisher = float(ewc_cfg.get("min_fisher", 1e-8))

        # Consolidated over completed tasks
        self.fisher = {}
        self.optimal_params = {}
        # Accumulator for current task (to be consolidated on task end)
        self.task_fisher_accum = {}
        self.task_fisher_steps = 0

        print(
            "INFO: EWC baseline enabled "
            f"(lambda={self.ewc_lambda}, fisher_decay={self.fisher_decay})"
        )

    def _named_trainable_params(self):
        return [(n, p) for n, p in self.wm.named_parameters() if p.requires_grad]

    def _compute_ewc_penalty(self):
        if self.ewc_lambda <= 0 or not self.fisher or not self.optimal_params:
            return torch.zeros((), device=self.device)

        penalty = torch.zeros((), device=self.device)
        for name, param in self._named_trainable_params():
            fisher = self.fisher.get(name, None)
            optimal = self.optimal_params.get(name, None)
            if fisher is None or optimal is None:
                continue
            penalty = penalty + (fisher * (param - optimal).pow(2)).mean()
        return penalty

    def _accumulate_fisher(self, base_loss):
        named_params = self._named_trainable_params()
        if not named_params:
            return
        names = [name for name, _ in named_params]
        params = [param for _, param in named_params]
        grads = torch.autograd.grad(
            base_loss, params, retain_graph=True, allow_unused=True
        )
        for name, grad in zip(names, grads):
            if grad is None:
                continue
            g2 = grad.detach().pow(2)
            if name not in self.task_fisher_accum:
                self.task_fisher_accum[name] = g2.clone()
            else:
                self.task_fisher_accum[name].add_(g2)
        self.task_fisher_steps += 1

    def _consolidate_task_fisher(self):
        if self.task_fisher_steps <= 0:
            return

        inv_steps = 1.0 / float(self.task_fisher_steps)
        for name, accum in self.task_fisher_accum.items():
            current_fisher = (accum * inv_steps).clamp_min(self.min_fisher)
            prev_fisher = self.fisher.get(name, None)
            if prev_fisher is None:
                self.fisher[name] = current_fisher.clone()
            else:
                self.fisher[name] = (
                    self.fisher_decay * prev_fisher
                    + (1.0 - self.fisher_decay) * current_fisher
                )

        for name, param in self._named_trainable_params():
            self.optimal_params[name] = param.detach().clone()

        self.task_fisher_accum = {}
        self.task_fisher_steps = 0

    def _perform_training_step(self, trans_obs_0, actions, e_obses):
        try:
            print("--- Starting LoRA+EWC Online Learning ---")

            rollout_start = time.time()
            i_z_obses_pred, _ = self.wm.rollout(obs_0=trans_obs_0, act=actions)
            rollout_time = time.time() - rollout_start

            encode_start = time.time()
            with torch.no_grad():
                trans_obs_gt = self.workspace.data_preprocessor.transform_obs(e_obses)
                trans_obs_gt = move_to_device(trans_obs_gt, self.device)
                i_z_obses_gt = self.wm.encode_obs(trans_obs_gt)
            encode_time = time.time() - encode_start

            loss_start = time.time()
            frameskip = self.workspace.frameskip
            gt_proprio_resampled = i_z_obses_gt["proprio"][:, ::frameskip, :].detach()
            gt_visual_resampled = i_z_obses_gt["visual"][:, ::frameskip, :, :].detach()

            proprio_loss = self.loss_fn(i_z_obses_pred["proprio"], gt_proprio_resampled)
            visual_loss = self.loss_fn(i_z_obses_pred["visual"], gt_visual_resampled)
            base_loss = (
                self.visual_loss_weight * visual_loss
                + self.proprio_loss_weight * proprio_loss
            )
            ewc_penalty = self._compute_ewc_penalty()
            total_loss = base_loss + self.ewc_lambda * ewc_penalty
            loss_time = time.time() - loss_start

            backward_start = time.time()
            self.optimizer.zero_grad()
            self._accumulate_fisher(base_loss)
            total_loss.backward()
            self.optimizer.step()
            backward_time = time.time() - backward_start

            print(
                f"LoRA+EWC losses - Visual: {visual_loss.item():.6f}, "
                f"Proprio: {proprio_loss.item():.6f}, Base: {base_loss.item():.6f}, "
                f"EWC penalty: {ewc_penalty.item():.6f}, Total: {total_loss.item():.6f}"
            )
            print(
                f"LoRA+EWC step timing - Rollout: {rollout_time:.4f}s, "
                f"Encode: {encode_time:.4f}s, Loss: {loss_time:.4f}s, "
                f"Backward: {backward_time:.4f}s, lambda={self.ewc_lambda}"
            )

            loss_value = total_loss.item()
            self.last_visual_loss = visual_loss.item()
            self.last_proprio_loss = proprio_loss.item()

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
            print(f"Error during LoRA+EWC training step: {e}")
            return None
        finally:
            if "i_z_obses_pred" in locals():
                del i_z_obses_pred
            if "i_z_obses_gt" in locals():
                del i_z_obses_gt
            if "total_loss" in locals():
                del total_loss
            torch.cuda.empty_cache()
            print("--- LoRA+EWC Online Update Complete ---")

    def on_task_end(self):
        self._consolidate_task_fisher()
        print(
            "LoRA+EWC task end consolidation complete: "
            f"fisher_terms={len(self.fisher)}, optimal_terms={len(self.optimal_params)}"
        )

    def export_state(self):
        trainable_state = {}
        for name, param in self._named_trainable_params():
            trainable_state[name] = param.detach().cpu().clone()

        fisher_state = {
            name: tensor.detach().cpu().clone() for name, tensor in self.fisher.items()
        }
        optimal_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.optimal_params.items()
        }
        return {
            "trainable_state": trainable_state,
            "fisher": fisher_state,
            "optimal_params": optimal_state,
            "adaptation_times": list(self.adaptation_times),
            "last_loss": self.last_loss,
            "last_visual_loss": self.last_visual_loss,
            "last_proprio_loss": self.last_proprio_loss,
        }

    def import_state(self, state):
        if not state:
            return

        trainable_state = state.get("trainable_state", {}) or {}
        for name, param in self._named_trainable_params():
            src = trainable_state.get(name, None)
            if src is None:
                continue
            param.data.copy_(src.to(device=param.device, dtype=param.dtype))

        fisher_state = state.get("fisher", {}) or {}
        optimal_state = state.get("optimal_params", {}) or {}
        self.fisher = {
            name: tensor.to(self.device) for name, tensor in fisher_state.items()
        }
        self.optimal_params = {
            name: tensor.to(self.device) for name, tensor in optimal_state.items()
        }
        self.task_fisher_accum = {}
        self.task_fisher_steps = 0
        self.adaptation_times = list(state.get("adaptation_times", []))
        self.last_loss = state.get("last_loss")
        self.last_visual_loss = state.get("last_visual_loss")
        self.last_proprio_loss = state.get("last_proprio_loss")
