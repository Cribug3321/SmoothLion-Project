import torch
from torch.optim.optimizer import Optimizer


class Lion(Optimizer):
    """复现原版 Lion 优化器 (Chen et al., NeurIPS 2023)"""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                # 1. 解耦权重衰减
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                # 2. 插值方向并取符号更新参数
                update = exp_avg.mul(beta1).add(grad, alpha=1.0 - beta1)
                p.add_(update.sign(), alpha=-lr)
                # 3. 更新一阶动量
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
        return loss


class SmoothLion(Optimizer):
    """创新改进版：尺度自适应平滑符号动量优化器 (Smooth-Lion)"""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0,
                 alpha=0.5, eps=1e-8):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if alpha <= 0.0:
            raise ValueError(f"Invalid smoothing factor alpha: {alpha}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay,
                        alpha=alpha, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            alpha = group["alpha"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                update = exp_avg.mul(beta1).add(grad, alpha=1.0 - beta1)
                # 层内 RMS 自适应温度缩放
                rms = update.pow(2).mean().add(eps).sqrt()
                tau = alpha * rms
                smooth_update = torch.tanh(update / tau)

                p.add_(smooth_update, alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
        return loss