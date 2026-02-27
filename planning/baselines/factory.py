def create_online_learner(workspace):
    """
    Create an online learner from lora.* config.
    Supported baseline_type:
      - standard
      - replay
      - ema
      - ewc
      - ensemble
      - proxy_oa (LoRA OFF + Full WM FT)
    """
    lora_cfg = workspace.cfg_dict.get("lora", {}) or {}
    baseline_type = str(lora_cfg.get("baseline_type", "standard")).lower()
    lora_enabled = bool(lora_cfg.get("enabled", False))
    use_ensemble = bool(lora_cfg.get("ensemble", False))

    if baseline_type == "proxy_oa":
        if lora_enabled:
            print("❌ Invalid config: proxy_oa requires lora.enabled=false.")
            raise ValueError(
                "proxy_oa requires lora.enabled=false. "
                "Please set lora.enabled=false for this baseline."
            )
        print("INFO: Proxy OA selected. LoRA is disabled by design.")
        from planning.baselines.online_proxy_oa import OnlineProxyOA

        return OnlineProxyOA(workspace=workspace)

    if not lora_enabled:
        print("INFO: Online learner disabled (lora.enabled=false).")
        return None

    if baseline_type not in {"standard", "replay", "ema", "ewc", "ensemble", "proxy_oa"}:
        print(
            f"⚠️  Unknown lora.baseline_type='{baseline_type}'. "
            "Falling back to current LoRA config."
        )
        baseline_type = "ensemble" if use_ensemble else "standard"

    if baseline_type == "replay":
        if use_ensemble:
            print(
                "⚠️  lora.baseline_type=replay takes priority. "
                "Ignoring lora.ensemble=true and using Replay baseline."
            )
        from planning.baselines.online_lora_replay import OnlineLoraReplay

        print("INFO: Replay LoRA training enabled. Initializing OnlineLoraReplay module.")
        return OnlineLoraReplay(workspace=workspace)

    if baseline_type == "ema":
        if use_ensemble:
            print(
                "⚠️  lora.baseline_type=ema takes priority. "
                "Ignoring lora.ensemble=true and using EMA baseline."
            )
        from planning.baselines.online_lora_ema import OnlineLoraEMA

        print("INFO: EMA LoRA training enabled. Initializing OnlineLoraEMA module.")
        return OnlineLoraEMA(workspace=workspace)

    if baseline_type == "ewc":
        if use_ensemble:
            print(
                "⚠️  lora.baseline_type=ewc takes priority. "
                "Ignoring lora.ensemble=true and using EWC baseline."
            )
        from planning.baselines.online_lora_ewc import OnlineLoraEWC

        print("INFO: EWC LoRA training enabled. Initializing OnlineLoraEWC module.")
        return OnlineLoraEWC(workspace=workspace)

    if baseline_type == "ensemble" or use_ensemble:
        from planning.lora_ensemble import EnsembleOnlineLora

        print("INFO: Ensemble LoRA training enabled. Initializing EnsembleOnlineLora module.")
        return EnsembleOnlineLora(workspace=workspace)

    from planning.online import OnlineLora

    print("INFO: Standard LoRA training enabled. Initializing OnlineLora module.")
    return OnlineLora(workspace=workspace)
