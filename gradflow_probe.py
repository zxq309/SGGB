#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SGGB Gradient-Flow Probe  (YOLO26 / ultralytics 8.4.80)
=======================================================

目的
----
为论文的“机制证据”图生成**真实数据**（不是占位、不是编的）：
量化并可视化 SGGB 梯度桥把 one-to-one(o2o) 分支的梯度放回共享 backbone/neck
特征后的效果。

原理（严谨、可复现）
--------------------
共享特征 xi 进入检测头，o2m 路直接用 xi，o2o 路用
    x_o2o = xi.detach() + λ·(xi - xi.detach())
因此 xi 上收到的总梯度 =  g_o2m  +  λ·g_o2o 。
 * λ=0  时 o2o 完全 detach，xi.grad = g_o2m（stock baseline 行为）
 * λ>0  时           xi.grad = g_o2m + λ·g_o2o
同一批图、同一份权重，跑两次反传后相减：
    g_o2o(隔离)  =  ( xi.grad|λ  −  xi.grad|0 ) / λ
这就精确地、无近似地隔离出“SGGB 到底往共享特征里放了什么梯度”。
逐层参数梯度范数同理对比 λ=0 与 λ>0，给出 backbone/neck 各层的梯度放大比。

产出
----
outdir/
  gradflow_layer_norms.csv     逐层参数梯度范数 (λ0, λX, 比值, 分组)
  gradflow_summary.json        聚合统计（backbone/neck 平均放大比等）
  gradmap_P{3,4,5}_lam0.npy     各金字塔层 λ=0 的空间梯度幅值图
  gradmap_P{3,4,5}_lamX.npy     λ=X 的空间梯度幅值图
  gradmap_P{3,4,5}_o2o.npy      隔离出的 o2o 梯度空间图 (核心)
  overlay_P{3,4,5}_o2o.png      o2o 梯度热力图叠加到样例图 (论文用图原料)
  sample_image.png             叠加所用的样例原图

用法
----
先在容器里、项目根目录下：
    export SGGB_LAMBDA=0.0 SGGB_SCHEDULE= CDG_BETA=0.0 DAS_W=0.0   # 脚本会自己覆盖
    python gradflow_probe.py \
        --weights runs/detect/sggb_cos_1280/weights/best.pt \
        --data ultralytics/cfg/datasets/tinyperson.yaml \
        --imgsz 1280 --batch 4 --nbatches 4 --lam 0.5 \
        --device 0 --out gradflow_out_sggbcos

建议至少跑两份权重各一次：
  1) baseline best.pt   —— 展示“若开桥，会往共享特征注入的梯度”
  2) sggb_cos best.pt   —— 展示“训练后模型上桥注入的梯度几何”
两份图并排即为机制证据。跑完把整个 outdir 打包发我。

注意
----
* 本脚本按 ultralytics 8.4.80 与本仓库 head.py 的 SGGB 实现写死接口。
* 分析用 mode='val'（无 mosaic 增强）+ BN 冻结（eval），保证确定性、可复现。
* 只测梯度，不更新权重，不写 checkpoint。
"""

import os, sys, json, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="训练好的 best.pt")
    p.add_argument("--data", required=True, help="数据集 yaml (取 val 划分)")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--nbatches", type=int, default=4, help="累积多少个 batch 求平均")
    p.add_argument("--lam", type=float, default=0.5, help="对比用的 SGGB λ")
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="gradflow_out")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def freeze_bn(module):
    """把所有 BN 置 eval，用 running stats，保证确定性；不影响 head.training。"""
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()


def group_of(layer_name: str) -> str:
    """按 ultralytics 命名把参数粗分到 backbone / neck / head。"""
    # model.model 是 Sequential；Detect 头是最后一层，其余按 index 靠后为 neck。
    # 这里用名字里的 head 关键字兜底，index 判断在主流程里做。
    n = layer_name.lower()
    if "one2one" in n or "one2many" in n or "cv2" in n or "cv3" in n or "dfl" in n:
        return "head"
    return "backbone_neck"


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---- 干净的开关环境：只留 SGGB，关 CDG/DAS，固定 λ（不走 schedule）----
    os.environ["CDG_BETA"] = "0.0"
    os.environ["DAS_W"] = "0.0"
    os.environ["SGGB_SCHEDULE"] = ""  # 固定 λ，隔离机制不受 epoch 调度干扰

    device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    )

    # ---- 加载模型（nn.Module）----
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.data import build_yolo_dataset, build_dataloader

    ymodel = YOLO(args.weights)
    model = ymodel.model.to(device)
    # 强制所有参数 requires_grad（checkpoint 可能 optimizer stripped 导致全是 False）
    model.requires_grad_(True)

    # ---- 补全训练超参（checkpoint 里只存了推理必要的 args，缺少 box/cls/dfl）----
    cfg = get_cfg(DEFAULT_CFG)          # 完整训练超参（有 .box .cls .dfl）
    model.args = cfg                    # 直接替换，覆盖掉残缺的 dict
    model.task = "detect"               # 显式声明任务

    # ---- 初始化训练 criterion（从 checkpoint 恢复通常为 None）----
    if model.criterion is None:
        from ultralytics.utils.loss import E2EDetectLoss
        model.criterion = E2EDetectLoss(model)

    model.train()          # 触发双头 + SGGB 前向路径
    freeze_bn(model)       # 但 BN 用 running stats，确定性

    head = model.model[-1]
    if not getattr(head, "end2end", False):
        print("[WARN] 检测头 end2end=False，SGGB 不生效，请确认这是 YOLO26 e2e 权重。")
    stride = int(max(int(head.stride.max()) if hasattr(head, "stride") else 32, 32))

    # ---- 构建 val dataloader（无增强、确定性）----
    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz = args.imgsz
    cfg.task = "detect"
    cfg.rect = False
    cfg.batch = args.batch
    data = check_det_dataset(args.data)
    val_path = data.get("val") or data.get("test") or data.get("train")
    dataset = build_yolo_dataset(cfg, val_path, args.batch, data, mode="val", stride=stride)
    loader = build_dataloader(dataset, args.batch, workers=0, shuffle=False)

    # ---- 在 head 输入上挂 pre-hook，retain_grad 抓共享特征梯度 ----
    captured = {"feats": None}

    def pre_hook(module, inputs):
        x = inputs[0]  # list[Tensor] 各金字塔层共享特征
        if isinstance(x, (list, tuple)):
            for xi in x:
                if xi.requires_grad:
                    xi.retain_grad()
            captured["feats"] = list(x)
        return None

    h = head.register_forward_pre_hook(pre_hook)

    def preprocess(batch):
        batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
        for k in ("batch_idx", "cls", "bboxes"):
            if k in batch and isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)
        return batch

    def one_pass(batch, lam):
        """单批单 λ 反传，返回 (逐层参数梯度范数 dict, 各层空间梯度图 list)。"""
        os.environ["SGGB_LAMBDA"] = str(lam)
        model.zero_grad(set_to_none=True)
        captured["feats"] = None
        loss, _ = model.loss(batch)
        if loss.dim() > 0:
            loss = loss.sum()
        loss.backward()
        # 逐层参数梯度范数
        pnorms = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                pnorms[name] = float(p.grad.detach().norm().item())
        # 共享特征空间梯度图： abs 在通道维求均值 -> (B,H,W) -> 批内求和
        smaps = []
        for xi in captured["feats"]:
            g = xi.grad
            if g is None:
                smaps.append(None)
            else:
                smaps.append(g.detach().abs().mean(dim=1).sum(dim=0).float().cpu().numpy())  # (H,W)
        return pnorms, smaps, float(loss.detach().item())

    # ---- 累积 nbatches ----
    lam = args.lam
    nlev = head.nl if hasattr(head, "nl") else 3
    acc_map0 = [None] * nlev
    acc_mapX = [None] * nlev
    acc_pn0, acc_pnX = {}, {}
    sample_img = None
    nb = 0

    for bi, batch in enumerate(loader):
        if nb >= args.nbatches:
            break
        batch = preprocess(batch)
        if sample_img is None:
            sample_img = (batch["img"][0].detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

        pn0, sm0, l0 = one_pass(batch, 0.0)
        pnX, smX, lX = one_pass(batch, lam)

        for k, v in pn0.items():
            acc_pn0[k] = acc_pn0.get(k, 0.0) + v
        for k, v in pnX.items():
            acc_pnX[k] = acc_pnX.get(k, 0.0) + v
        for i in range(nlev):
            if sm0[i] is not None:
                acc_map0[i] = sm0[i] if acc_map0[i] is None else acc_map0[i] + sm0[i]
            if smX[i] is not None:
                acc_mapX[i] = smX[i] if acc_mapX[i] is None else acc_mapX[i] + smX[i]
        nb += 1
        print(f"[batch {nb}/{args.nbatches}] loss λ0={l0:.4f}  λ{lam}={lX:.4f}")

    h.remove()
    if nb == 0:
        sys.exit("没有取到任何 batch，检查 --data 的 val 划分是否存在。")

    # ---- 逐层参数梯度范数表 ----
    import csv
    names = sorted(set(acc_pn0) | set(acc_pnX))
    # 用 model.model 的 index 判断 backbone/neck/head：Detect 是最后一个子模块
    head_idx = len(model.model) - 1
    rows = []
    for name in names:
        g0 = acc_pn0.get(name, 0.0) / nb
        gX = acc_pnX.get(name, 0.0) / nb
        ratio = (gX / g0) if g0 > 1e-12 else float("nan")
        try:
            top_idx = int(name.split(".")[1])  # model.<idx>.<...>
        except Exception:
            top_idx = -1
        grp = "head" if top_idx == head_idx else "backbone_neck"
        rows.append((name, grp, g0, gX, ratio))

    with open(os.path.join(args.out, "gradflow_layer_norms.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "group", "grad_norm_lam0", f"grad_norm_lam{lam}", "ratio_lamX_over_lam0"])
        for r in rows:
            w.writerow(r)

    # ---- 聚合统计 ----
    bn_ratios = [r[4] for r in rows if r[1] == "backbone_neck" and r[4] == r[4]]
    summary = {
        "weights": args.weights,
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "nbatches": nb,
        "lambda": lam,
        "backbone_neck_mean_grad_ratio": float(np.mean(bn_ratios)) if bn_ratios else None,
        "backbone_neck_median_grad_ratio": float(np.median(bn_ratios)) if bn_ratios else None,
        "note": "ratio>1 表示 SGGB 使共享 backbone/neck 层收到更多梯度；隔离 o2o 图见 gradmap_*_o2o.npy",
    }
    with open(os.path.join(args.out, "gradflow_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- 空间梯度图 + 隔离 o2o + 叠加热力图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except Exception:
        plt = None

    level_names = ["P3", "P4", "P5"][:nlev]
    for i in range(nlev):
        if acc_map0[i] is None or acc_mapX[i] is None:
            continue
        m0 = acc_map0[i] / nb
        mX = acc_mapX[i] / nb
        o2o = (mX - m0) / max(lam, 1e-9)  # 隔离出的 o2o 梯度
        np.save(os.path.join(args.out, f"gradmap_{level_names[i]}_lam0.npy"), m0)
        np.save(os.path.join(args.out, f"gradmap_{level_names[i]}_lamX.npy"), mX)
        np.save(os.path.join(args.out, f"gradmap_{level_names[i]}_o2o.npy"), o2o)

        if plt is not None and sample_img is not None:
            H, W = sample_img.shape[:2]
            heat = np.clip(o2o, 0, None)
            if heat.max() > 0:
                heat = heat / heat.max()
            heat_up = np.array(
                torch.nn.functional.interpolate(
                    torch.tensor(heat)[None, None].float(), size=(H, W), mode="bilinear", align_corners=False
                )[0, 0]
            )
            fig, ax = plt.subplots(figsize=(6, 6 * H / W))
            ax.imshow(sample_img)
            ax.imshow(heat_up, cmap="jet", alpha=0.45)
            ax.set_title(f"SGGB o2o gradient into shared feats ({level_names[i]})")
            ax.axis("off")
            fig.savefig(os.path.join(args.out, f"overlay_{level_names[i]}_o2o.png"),
                        bbox_inches="tight", dpi=200)
            plt.close(fig)

    if plt is not None and sample_img is not None:
        import matplotlib.pyplot as plt
        plt.imsave(os.path.join(args.out, "sample_image.png"), sample_img)

    print("\n完成。输出目录：", os.path.abspath(args.out))
    print("backbone/neck 平均梯度放大比 =", summary["backbone_neck_mean_grad_ratio"])
    print("把整个目录打包发回即可用于机制图。")


if __name__ == "__main__":
    main()
