import math

import torch
import torch.nn as nn


def build_parameter_groups(model, weight_decay=0.05):
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Invalid weight decay.")

    decay = []
    no_decay = []

    decay_names = []
    no_decay_names = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        exclude_decay = (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or "relative_position_bias_table" in name
            or "absolute_pos_embed" in name
        )

        if exclude_decay:
            no_decay.append(parameter)
            no_decay_names.append(name)
        else:
            decay.append(parameter)
            decay_names.append(name)

    groups = []

    if decay:
        groups.append({
            "params": decay,
            "weight_decay": weight_decay,
            "group_name": "decay",
        })

    if no_decay:
        groups.append({
            "params": no_decay,
            "weight_decay": 0.0,
            "group_name": "no_decay",
        })

    expected = {
        id(p)
        for p in model.parameters()
        if p.requires_grad
    }

    assigned = [
        id(p)
        for group in groups
        for p in group["params"]
    ]

    if not expected:
        raise ValueError("Model has no trainable parameters.")

    if len(assigned) != len(set(assigned)):
        raise RuntimeError("Duplicate optimizer parameters.")

    if set(assigned) != expected:
        raise RuntimeError("Incomplete parameter grouping.")

    summary = {
        "decay_tensors": len(decay),
        "no_decay_tensors": len(no_decay),
        "decay_parameters": sum(p.numel() for p in decay),
        "no_decay_parameters": sum(p.numel() for p in no_decay),
        "total_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "decay_names": decay_names,
        "no_decay_names": no_decay_names,
    }

    return groups, summary


def build_optimizer(model, config):
    if config.optimizer != "adamw":
        raise ValueError("Only AdamW is currently supported.")

    groups, summary = build_parameter_groups(
        model,
        weight_decay=config.weight_decay,
    )

    optimizer = torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=1e-8,
        weight_decay=config.weight_decay,
        foreach=False,
        fused=config.optimizer_implementation == "fused",
    )

    summary["implementation"] = config.optimizer_implementation
    return optimizer, summary


def get_learning_rates(optimizer):
    return [
        group["lr"]
        for group in optimizer.param_groups
    ]


def clip_gradients(model, max_norm=1.0):
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("Invalid gradient clipping norm.")

    parameters = [
        p for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]

    if not parameters:
        raise RuntimeError("No gradients available.")

    total_norm = nn.utils.clip_grad_norm_(
        parameters,
        max_norm=max_norm,
        error_if_nonfinite=True,
        foreach=False,
    )

    return total_norm


def get_optimizer_memory(optimizer):
    total_bytes = 0
    tensor_count = 0

    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                total_bytes += (
                    value.numel() * value.element_size()
                )
                tensor_count += 1

    return {
        "state_tensors": tensor_count,
        "state_memory_bytes": total_bytes,
        "state_memory_mib": total_bytes / (1024 ** 2),
    }


def print_optimizer_summary(optimizer, summary):
    print("\nTITAN - OPTIMIZER SUMMARY")
    print("Optimizer:", type(optimizer).__name__)

    for group in optimizer.param_groups:
        count = sum(p.numel() for p in group["params"])

        print(
            f"Group: {group['group_name']} | "
            f"Parameters: {count:,} | "
            f"Weight Decay: {group['weight_decay']} | "
            f"LR: {group['lr']:.8f}"
        )

    print(
        f"Total Trainable Parameters: "
        f"{summary['total_parameters']:,}"
    )
