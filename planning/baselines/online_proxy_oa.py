import time

import torch

from utils import move_to_device


class OnlineProxyOA:
    """
    Proxy Online Agent baseline:
    - LoRA disabled
    - Full world-model fine-tuning (all parameters trainable)
    """

    def __init__(self, workspace):
        self.workspace = workspace
        self.wm = workspace.wm
        self.cfg = workspace.cfg_dict.get("lora", {}) or {}
        self.proxy_cfg = self.cfg.get("proxy", {}) or {}
        self.device = next(self.wm.parameters()).device

        if self.cfg.get("enabled", False):
            raise ValueError(
                "proxy_oa requires lora.enabled=false. "
                "Set lora.enabled=false when lora.baseline_type=proxy_oa."
            )

        self.is_online_lora = False
        self.hybrid_enabled = False
        self.task_based_stacking = False
        self.loss_based_stacking = False
        self.task_changed = False
        self.stack_history = []
        self.save_on_task_end = False

        self.visual_loss_weight = self.cfg.get("visual_loss_weight", 1.0)
        self.proprio_loss_weight = self.cfg.get("proprio_loss_weight", 0.3)
        self.grad_clip_norm = float(self.proxy_cfg.get("grad_clip_norm", 1.0))
        self.lr = float(self.proxy_cfg.get("lr", 1e-5))
        self.inner_steps = int(self.proxy_cfg.get("inner_steps", 1))
        self.encoder_lr_scale = float(self.proxy_cfg.get("encoder_lr_scale", 0.2))
        self.predictor_lr_scale = float(self.proxy_cfg.get("predictor_lr_scale", 1.0))
        self.head_lr_scale = float(self.proxy_cfg.get("head_lr_scale", 1.0))
        self.decoder_lr_scale = float(self.proxy_cfg.get("decoder_lr_scale", 0.5))
        self.l2sp_lambda = float(self.proxy_cfg.get("l2sp_lambda", 0.0))
        self.sync_timing = bool(self.proxy_cfg.get("sync_timing", False))

        # Full FT: unfreeze all parameters in world model.
        for param in self.wm.parameters():
            param.requires_grad = True

        params_to_train = [p for p in self.wm.parameters() if p.requires_grad]
        if not params_to_train:
            raise ValueError("No trainable parameters found for Proxy OA.")

        self.optimizer = self._build_optimizer()
        self.loss_fn = torch.nn.MSELoss()
        self.anchor_params = {}
        if self.l2sp_lambda > 0:
            # L2-SP anchor to stabilize aggressive full-FT while still adapting online.
            self.anchor_params = {
                n: p.detach().clone()
                for n, p in self.wm.named_parameters()
                if p.requires_grad
            }

        self.last_loss = None
        self.last_visual_loss = None
        self.last_proprio_loss = None
        self.adaptation_times = []
        self.peak_gpu_memory_mb = 0.0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        total_params = sum(p.numel() for p in self.wm.parameters())
        trainable_params = sum(p.numel() for p in self.wm.parameters() if p.requires_grad)
        print("INFO: Proxy OA enabled (LoRA OFF + Full WM Fine-tuning).")
        print(
            "INFO: Proxy OA optimizer=AdamW, "
            f"lr={self.lr}, grad_clip_norm={self.grad_clip_norm}, "
            f"inner_steps={self.inner_steps}, l2sp_lambda={self.l2sp_lambda}"
        )
        print(
            f"INFO: full_wm_trainable_params={trainable_params:,} / total_params={total_params:,}"
        )
        for i, pg in enumerate(self.optimizer.param_groups):
            print(
                f"INFO: Proxy OA param_group[{i}] name={pg.get('name', 'group')} "
                f"lr={pg['lr']}"
            )

    def _build_optimizer(self):
        seen = set()

        def collect_params(module):
            params = []
            if module is None:
                return params
            for p in module.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
            return params

        groups = []
        group_specs = [
            ("encoder", getattr(self.wm, "encoder", None), self.encoder_lr_scale),
            ("predictor", getattr(self.wm, "predictor", None), self.predictor_lr_scale),
            ("proprio_encoder", getattr(self.wm, "proprio_encoder", None), self.head_lr_scale),
            ("action_encoder", getattr(self.wm, "action_encoder", None), self.head_lr_scale),
            ("decoder", getattr(self.wm, "decoder", None), self.decoder_lr_scale),
        ]

        for name, module, scale in group_specs:
            params = collect_params(module)
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": self.lr * scale,
                        "name": name,
                    }
                )

        remaining = []
        for p in self.wm.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                remaining.append(p)
        if remaining:
            groups.append({"params": remaining, "lr": self.lr, "name": "remaining"})

        return torch.optim.AdamW(groups)

    def _l2sp_penalty(self):
        if self.l2sp_lambda <= 0 or not self.anchor_params:
            return None
        reg = None
        for name, p in self.wm.named_parameters():
            if not p.requires_grad:
                continue
            anchor = self.anchor_params.get(name)
            if anchor is None:
                continue
            diff = (p - anchor).pow(2).mean()
            reg = diff if reg is None else reg + diff
        return reg

    def update(self, trans_obs_0, actions, e_obses):
        if self.sync_timing and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        start_time = time.time()
        total_loss_value = self._perform_training_step(trans_obs_0, actions, e_obses)
        if self.sync_timing and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        adaptation_time = time.time() - start_time
        self.adaptation_times.append(adaptation_time)
        print(f"Proxy OA adaptation time: {adaptation_time:.4f} seconds")

        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
            self.peak_gpu_memory_mb = max(self.peak_gpu_memory_mb, float(peak_mb))
            print(f"Proxy OA peak GPU memory (MB): {self.peak_gpu_memory_mb:.2f}")

        if total_loss_value is not None:
            self.last_loss = total_loss_value

    def _perform_training_step(self, trans_obs_0, actions, e_obses):
        try:
            print("--- Starting Proxy OA Online Learning ---")

            encode_start = time.time()
            with torch.no_grad():
                trans_obs_gt = self.workspace.data_preprocessor.transform_obs(e_obses)
                trans_obs_gt = move_to_device(trans_obs_gt, self.device)
                i_z_obses_gt = self.wm.encode_obs(trans_obs_gt)
            encode_time = time.time() - encode_start

            frameskip = self.workspace.frameskip
            gt_proprio_resampled = i_z_obses_gt["proprio"][:, ::frameskip, :].detach()
            gt_visual_resampled = i_z_obses_gt["visual"][:, ::frameskip, :, :].detach()

            rollout_time_total = 0.0
            opt_time_total = 0.0
            visual_loss = None
            proprio_loss = None
            total_loss = None

            for inner_idx in range(self.inner_steps):
                rollout_start = time.time()
                i_z_obses_pred, _ = self.wm.rollout(obs_0=trans_obs_0, act=actions)
                rollout_time_total += time.time() - rollout_start

                opt_start = time.time()
                proprio_loss = self.loss_fn(i_z_obses_pred["proprio"], gt_proprio_resampled)
                visual_loss = self.loss_fn(i_z_obses_pred["visual"], gt_visual_resampled)
                total_loss = (
                    self.visual_loss_weight * visual_loss
                    + self.proprio_loss_weight * proprio_loss
                )
                l2sp_pen = self._l2sp_penalty()
                if l2sp_pen is not None:
                    total_loss = total_loss + self.l2sp_lambda * l2sp_pen

                self.optimizer.zero_grad()
                total_loss.backward()
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.grad_clip_norm)
                self.optimizer.step()
                opt_time_total += time.time() - opt_start

                if 'i_z_obses_pred' in locals():
                    del i_z_obses_pred

            print(
                f"Proxy OA step timing - Rollout(avg): {rollout_time_total / max(self.inner_steps, 1):.4f}s, "
                f"Encode(one): {encode_time:.4f}s, Opt(avg): {opt_time_total / max(self.inner_steps, 1):.4f}s, "
                f"inner_steps={self.inner_steps}"
            )
            print(
                f"Proxy OA losses - Visual: {visual_loss.item():.6f}, "
                f"Proprio: {proprio_loss.item():.6f}, Total: {total_loss.item():.6f}"
            )

            self.last_visual_loss = visual_loss.item()
            self.last_proprio_loss = proprio_loss.item()
            loss_value = total_loss.item()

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
            print(f"Error during Proxy OA training step: {e}")
            return None
        finally:
            if "i_z_obses_gt" in locals():
                del i_z_obses_gt
            if "total_loss" in locals():
                del total_loss
            print("--- Proxy OA Online Update Complete ---")

    def compute_loss_only(self, trans_obs_0, actions, e_obses):
        try:
            with torch.no_grad():
                i_z_obses_pred, _ = self.wm.rollout(obs_0=trans_obs_0, act=actions)
                trans_obs_gt = self.workspace.data_preprocessor.transform_obs(e_obses)
                trans_obs_gt = move_to_device(trans_obs_gt, self.device)
                i_z_obses_gt = self.wm.encode_obs(trans_obs_gt)

                frameskip = self.workspace.frameskip
                gt_proprio_resampled = i_z_obses_gt["proprio"][:, ::frameskip, :]
                gt_visual_resampled = i_z_obses_gt["visual"][:, ::frameskip, :, :]

                proprio_loss = self.loss_fn(i_z_obses_pred["proprio"], gt_proprio_resampled)
                visual_loss = self.loss_fn(i_z_obses_pred["visual"], gt_visual_resampled)
                total_loss = (
                    self.visual_loss_weight * visual_loss
                    + self.proprio_loss_weight * proprio_loss
                )

                metrics = {
                    "visual_loss": float(visual_loss.item()),
                    "proprio_loss": float(proprio_loss.item()),
                    "total_loss": float(total_loss.item()),
                }
                self.last_visual_loss = metrics["visual_loss"]
                self.last_proprio_loss = metrics["proprio_loss"]
                self.last_loss = metrics["total_loss"]
                return metrics
        except Exception as e:
            print(f"Error computing Proxy OA evaluation loss: {e}")
            return None

    def export_state(self):
        return {
            "model_state_dict": self.wm.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "adaptation_times": list(self.adaptation_times),
            "peak_gpu_memory_mb": float(self.peak_gpu_memory_mb),
            "last_loss": self.last_loss,
            "last_visual_loss": self.last_visual_loss,
            "last_proprio_loss": self.last_proprio_loss,
        }

    def import_state(self, state):
        if not state:
            return
        model_state = state.get("model_state_dict")
        if model_state is not None:
            self.wm.load_state_dict(model_state, strict=False)
        optimizer_state = state.get("optimizer_state_dict")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
        self.adaptation_times = list(state.get("adaptation_times", []))
        self.peak_gpu_memory_mb = float(state.get("peak_gpu_memory_mb", 0.0))
        self.last_loss = state.get("last_loss")
        self.last_visual_loss = state.get("last_visual_loss")
        self.last_proprio_loss = state.get("last_proprio_loss")

    def on_task_end(self):
        print(
            "Proxy OA task end summary: "
            f"updates={len(self.adaptation_times)}, peak_gpu_memory_mb={self.peak_gpu_memory_mb:.2f}"
        )

    # No-op helpers for interface compatibility with LoRA paths.
    def check_task_change(self, _new_task_id):
        return False

    def reset_task_changed_flag(self):
        return None

    def update_and_reset_lora_parameters(self):
        return None

    def save_current_lora_member(self, *args, **kwargs):
        return False
