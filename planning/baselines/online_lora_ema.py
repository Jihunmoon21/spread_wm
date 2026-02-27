import time

import torch

from planning.online import OnlineLora
from utils import move_to_device


class OnlineLoraEMA(OnlineLora):
    """
    LoRA + EMA regularization baseline.
    Keeps the standard OnlineLora flow and adds an EMA-anchor penalty term.
    """

    def __init__(self, workspace):
        super().__init__(workspace)
        ema_cfg = self.cfg.get("ema", {}) or {}
        self.ema_decay = float(ema_cfg.get("decay", 0.99))
        self.ema_lambda = float(ema_cfg.get("lambda", 1e-2))
        self.shadow_params = self._build_shadow_params()
        print(
            f"INFO: EMA baseline enabled (decay={self.ema_decay}, lambda={self.ema_lambda})"
        )

    def _build_shadow_params(self):
        shadows = {}
        for name, param in self.wm.named_parameters():
            if param.requires_grad:
                shadows[name] = param.detach().clone()
        return shadows

    def _compute_ema_penalty(self):
        if self.ema_lambda <= 0 or not self.shadow_params:
            return torch.zeros((), device=self.device)

        penalty = torch.zeros((), device=self.device)
        for name, param in self.wm.named_parameters():
            if not param.requires_grad:
                continue
            shadow = self.shadow_params.get(name, None)
            if shadow is None:
                continue
            penalty = penalty + (param - shadow).pow(2).mean()
        return penalty

    def _update_shadow_params(self):
        if not self.shadow_params:
            return
        for name, param in self.wm.named_parameters():
            if not param.requires_grad:
                continue
            shadow = self.shadow_params.get(name, None)
            if shadow is None:
                self.shadow_params[name] = param.detach().clone()
                continue
            shadow.mul_(self.ema_decay).add_(param.detach(), alpha=1.0 - self.ema_decay)

    def _perform_training_step(self, trans_obs_0, actions, e_obses):
        try:
            print("--- Starting LoRA+EMA Online Learning ---")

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
            ema_penalty = self._compute_ema_penalty()
            total_loss = base_loss + self.ema_lambda * ema_penalty
            loss_time = time.time() - loss_start

            backward_start = time.time()
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self._update_shadow_params()
            backward_time = time.time() - backward_start

            print(
                f"LoRA+EMA losses - Visual: {visual_loss.item():.6f}, "
                f"Proprio: {proprio_loss.item():.6f}, Base: {base_loss.item():.6f}, "
                f"EMA penalty: {ema_penalty.item():.6f}, Total: {total_loss.item():.6f}"
            )
            print(
                f"LoRA+EMA step timing - Rollout: {rollout_time:.4f}s, "
                f"Encode: {encode_time:.4f}s, Loss: {loss_time:.4f}s, "
                f"Backward: {backward_time:.4f}s, decay={self.ema_decay}, lambda={self.ema_lambda}"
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
            print(f"Error during LoRA+EMA training step: {e}")
            return None
        finally:
            if "i_z_obses_pred" in locals():
                del i_z_obses_pred
            if "i_z_obses_gt" in locals():
                del i_z_obses_gt
            if "total_loss" in locals():
                del total_loss
            torch.cuda.empty_cache()
            print("--- LoRA+EMA Online Update Complete ---")

    def _reset_optimizer_for_new_lora(self):
        super()._reset_optimizer_for_new_lora()
        self.shadow_params = self._build_shadow_params()
        print("LoRA+EMA shadow parameters reset after stacking.")
