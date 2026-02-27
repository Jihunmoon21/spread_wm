import copy
import random
from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    """Simple rollout-level replay buffer with FIFO eviction and memory cap."""

    def __init__(self, max_rollouts=512, max_memory_mb=5000):
        self.max_rollouts = int(max_rollouts)
        self.max_memory_mb = float(max_memory_mb)
        self.max_memory_bytes = int(self.max_memory_mb * 1024 * 1024)

        self._entries = deque()
        self._total_bytes = 0
        self._total_added = 0
        self._total_evicted = 0

    def __len__(self):
        return len(self._entries)

    def _clone_for_storage(self, value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, np.ndarray):
            return np.array(value, copy=True)
        if isinstance(value, dict):
            return {k: self._clone_for_storage(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._clone_for_storage(v) for v in value)
        return copy.deepcopy(value)

    def _estimate_nbytes(self, value):
        if torch.is_tensor(value):
            return int(value.numel() * value.element_size())
        if isinstance(value, np.ndarray):
            return int(value.nbytes)
        if isinstance(value, dict):
            return int(sum(self._estimate_nbytes(v) for v in value.values()))
        if isinstance(value, (list, tuple)):
            return int(sum(self._estimate_nbytes(v) for v in value))
        return 0

    def _entry_nbytes(self, entry):
        return (
            self._estimate_nbytes(entry["trans_obs_0"])
            + self._estimate_nbytes(entry["actions"])
            + self._estimate_nbytes(entry["e_obses"])
        )

    def _evict_if_needed(self):
        while self._entries and (
            len(self._entries) > self.max_rollouts
            or self._total_bytes > self.max_memory_bytes
        ):
            oldest = self._entries.popleft()
            self._total_bytes -= int(oldest.get("_nbytes", 0))
            self._total_evicted += 1

    def add(self, trans_obs_0, actions, e_obses, task_id=None):
        entry = {
            "task_id": int(task_id) if task_id is not None else None,
            "trans_obs_0": self._clone_for_storage(trans_obs_0),
            "actions": self._clone_for_storage(actions),
            "e_obses": self._clone_for_storage(e_obses),
        }
        entry["_nbytes"] = self._entry_nbytes(entry)
        self._entries.append(entry)
        self._total_bytes += entry["_nbytes"]
        self._total_added += 1
        self._evict_if_needed()

    def _concat(self, values):
        if not values:
            return None
        if len(values) == 1:
            return self._clone_for_storage(values[0])

        first = values[0]
        if torch.is_tensor(first) and all(torch.is_tensor(v) for v in values):
            return torch.cat(values, dim=0)
        if isinstance(first, np.ndarray) and all(isinstance(v, np.ndarray) for v in values):
            return np.concatenate(values, axis=0)

        raise TypeError(f"Unsupported replay value type for concat: {type(first)}")

    def sample(self, batch_size, current_task_id=None, prev_tasks_only=True):
        if not self._entries:
            return None

        batch_size = max(1, int(batch_size))
        candidate_indices = []
        for idx, entry in enumerate(self._entries):
            entry_task_id = entry.get("task_id")
            if prev_tasks_only and current_task_id is not None and entry_task_id == int(current_task_id):
                continue
            candidate_indices.append(idx)

        if not candidate_indices:
            return None

        num_to_sample = min(batch_size, len(candidate_indices))
        sampled_indices = random.sample(candidate_indices, k=num_to_sample)
        sampled_entries = [self._entries[i] for i in sampled_indices]

        trans_obs_0 = self._concat([entry["trans_obs_0"] for entry in sampled_entries])
        actions = self._concat([entry["actions"] for entry in sampled_entries])
        e_obses = self._concat([entry["e_obses"] for entry in sampled_entries])
        task_ids = [entry.get("task_id") for entry in sampled_entries]

        return {
            "trans_obs_0": trans_obs_0,
            "actions": actions,
            "e_obses": e_obses,
            "task_ids": task_ids,
            "sampled_items": len(sampled_entries),
        }

    def get_stats(self):
        return {
            "buffer_items": len(self._entries),
            "buffer_memory_mb": float(self._total_bytes) / (1024.0 * 1024.0),
            "buffer_max_rollouts": self.max_rollouts,
            "buffer_max_memory_mb": self.max_memory_mb,
            "total_added": self._total_added,
            "total_evicted": self._total_evicted,
        }

    def export_state(self):
        return {
            "entries": list(self._entries),
            "total_bytes": int(self._total_bytes),
            "total_added": int(self._total_added),
            "total_evicted": int(self._total_evicted),
            "max_rollouts": int(self.max_rollouts),
            "max_memory_mb": float(self.max_memory_mb),
        }

    def import_state(self, state):
        if not state:
            return
        self.max_rollouts = int(state.get("max_rollouts", self.max_rollouts))
        self.max_memory_mb = float(state.get("max_memory_mb", self.max_memory_mb))
        self.max_memory_bytes = int(self.max_memory_mb * 1024 * 1024)

        entries = state.get("entries", []) or []
        self._entries = deque(entries)
        self._total_bytes = int(state.get("total_bytes", 0))
        if self._total_bytes <= 0 and self._entries:
            self._total_bytes = sum(int(e.get("_nbytes", 0)) for e in self._entries)
        self._total_added = int(state.get("total_added", len(self._entries)))
        self._total_evicted = int(state.get("total_evicted", 0))
        self._evict_if_needed()
