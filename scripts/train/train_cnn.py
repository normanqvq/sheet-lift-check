# -*- coding: utf-8 -*-
"""Fine-tune ResNet-18 to decide whether the film lifted.

    python train_cnn.py --index index.csv --roi roi.json --out out --test-days 1
                        [--input pair|after] [--no-gain] [--sources onsite,sequence]

--input after uses the after picture only (no light compensation then).

1. The last --test-days days are the test set.
2. Cross-validation by sheet inside the training set gives scores to set the threshold with.
3. One model is trained on the whole training set and scores the test set.
Each model first trains the last layer with a frozen backbone, then everything with a small
learning rate. Writes cnn_seed<n>.pt and cnn_seed<n>_scores.json for evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as ds  # noqa: E402

# ======== 数据 ======== #

class PairSet(torch.utils.data.Dataset):
    """已经切好的照片对。"""

    def __init__(self, crops, labels, augment: bool, seed: int = 0, mode: str = "pair"):
        if mode not in ds.INPUTS:
            raise ValueError(f"mode 只能是 {ds.INPUTS} 之一")
        self.crops, self.labels, self.augment, self.mode = crops, labels, augment, mode
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        crop, dx, dy = self.crops[i], 0, 0
        if self.augment:
            # 平移 ±10、噪声 2 个灰度级，都按缩小后的小图算：框大框小效果一样
            dx, dy = (int(v) for v in self.rng.integers(-ds.MARGIN, ds.MARGIN + 1, 2))
            # 亮度 ±20%：两张图乘同一个数（模拟灯整体变亮变暗，不改变两张图之间的关系）
            crop = crop * self.rng.uniform(0.8, 1.2)
            # 噪声两张图各自独立
            crop = np.clip(crop + self.rng.normal(0, 2.0, crop.shape), 0, 255).astype(np.float32)
        x = ds.to_input(crop, dx, dy, mode=self.mode)
        if self.mode == "after":
            # 三层都是吸后图（0..1），粗略地移到 0 附近
            x = (x - 0.5) / 0.25
        else:
            # 前两层 0..1、第三层 -1..1，粗略地移到 0 附近
            x[:2] = (x[:2] - 0.5) / 0.25
            x[2] = x[2] / 0.25
        return torch.from_numpy(x), torch.tensor(float(self.labels[i]))


# ======== 模型和训练 ======== #

def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


WEIGHTS_FILE = "resnet18-f37072fd.pth"


def build_model(pretrained: bool) -> torch.nn.Module:
    """ResNet-18，最后一层换成一个输出（起来了的分数，过 sigmoid 之前）。"""
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = torchvision.models.resnet18(weights=weights)
    except Exception as e:  # 没有联网、代理拦截等
        folder = Path(torch.hub.get_dir()) / "checkpoints"
        raise SystemExit(
            f"下载 ImageNet 预训练参数失败（{type(e).__name__}: {e}）。\n"
            f"请在能上网的电脑上下载 https://download.pytorch.org/models/{WEIGHTS_FILE}\n"
            f"放到这个文件夹里再运行：{folder}") from None
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


def run_epochs(model, loader, device, epochs: int, lr: float, pos_weight: float, head_only: bool) -> float:
    """训练若干轮，返回最后一轮的平均损失。head_only=True 时主干冻结。"""
    for name, p in model.named_parameters():
        p.requires_grad = (not head_only) or name.startswith("fc.")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    last = float("nan")
    for _ in range(epochs):
        # 主干冻结时它的归一化层也不更新统计量：否则几十张图就会把预训练的统计量冲掉
        model.eval() if head_only else model.train()
        if head_only:
            model.fc.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        last = total / max(n, 1)
    return last


def predict(model, crops, device, batch: int = 32, mode: str = "pair") -> list[float]:
    """给每一对打分（0 到 1，越大越像成功）。不做数据增强。"""
    model.eval()
    loader = torch.utils.data.DataLoader(PairSet(crops, [0] * len(crops), augment=False, mode=mode), batch_size=batch)
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out += torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().tolist()
    return [float(v) for v in out]


def train_one(crops, labels, args, device, seed: int) -> torch.nn.Module:
    """在给定的样本上训练一个模型。"""
    if len(set(labels)) < 2:
        raise ValueError("训练需要成功和没成功两类样本")
    torch.manual_seed(seed)
    model = build_model(not args.no_pretrained).to(device)
    data = PairSet(crops, labels, augment=True, seed=seed, mode=args.input)
    # 归一化层在训练模式下不能只拿到 1 个样本：最后一批正好剩 1 个时把它丢掉
    drop = len(data) > args.batch and len(data) % args.batch == 1
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, drop_last=drop, generator=gen)
    n_pos = sum(labels)
    # 两类数量不平衡时按类别加权：少的那一类每个样本的权重更大
    pos_weight = (len(labels) - n_pos) / max(n_pos, 1)
    run_epochs(model, loader, device, args.epochs_head, args.lr_head, pos_weight, head_only=True)
    run_epochs(model, loader, device, args.epochs_full, args.lr_full, pos_weight, head_only=False)
    return model


def cv_then_final(crops, labels, train: list[int], test: list[int], folds, args, device, seed: int, say=None):
    """在 train 这些样本内部做交叉验证，再用全部 train 训练一个模型给 test 打分。

    train、test 是 crops / labels 里的下标；folds 是 ds.group_kfold 对 train 这些样本（按顺序）分出来的折。
    返回（train 里每个样本的交叉验证分数, test 里每个样本的分数, 最终的模型），顺序和 train、test 相同。
    *** test 里的样本不参与任何一次训练；train 里每个样本的交叉验证分数都来自没见过它那一折的模型 ***
    """
    take = lambda idx, seq: [seq[i] for i in idx]
    cv = {}
    for f, (tr, va) in enumerate(folds):
        tr_idx, va_idx = take(tr, train), take(va, train)
        model = train_one(take(tr_idx, crops), take(tr_idx, labels), args, device, seed * 100 + f + 1)
        for i, s in zip(va_idx, predict(model, take(va_idx, crops), device, mode=args.input)):
            cv[i] = s
        if say:
            say(f + 1, len(folds))
    model = train_one(take(train, crops), take(train, labels), args, device, seed)
    return [cv[i] for i in train], predict(model, take(test, crops), device, mode=args.input), model


# ======== 入口 ======== #

def parse(argv=None):
    p = argparse.ArgumentParser(description="微调 ResNet-18 判断起膜")
    p.add_argument("--index", required=True, help="清单 CSV")
    p.add_argument("--roi", required=True, help="roi.json")
    p.add_argument("--out", required=True, help="输出文件夹")
    p.add_argument("--test-days", type=int, default=1, help="最后几天的样本作测试集")
    p.add_argument("--folds", type=int, default=5, help="训练集内部交叉验证的折数")
    ds.add_training_options(p)
    return p.parse_args(argv)


def main(argv=None) -> Path:
    ds.console_safe()
    args = parse(argv)
    rows = ds.read_index(args.index, sources=ds.parse_sources(args.sources))
    use_before = args.input == "pair"
    if not use_before:
        # 只看吸后图：补偿光照要用吸前图，所以一定不做。指纹里也按“不补偿”记。
        args.no_gain = True
    missing = [r["pair_id"] for r in rows if use_before and not r["before"]]
    if missing:
        raise SystemExit(f"清单里有 {len(missing)} 行没有填吸前图（例如 {missing[:5]}）：--input pair 需要吸前图。"
                         "没有吸前图时用 --input after")
    name = "cnn_seed" if use_before else "cnn_after_seed"
    roi = ds.read_roi(args.roi)
    train, test = ds.split_by_date(rows, args.test_days)
    device = pick_device(args.device)
    # ---- 先把会让整次训练白跑的问题查掉：输出文件夹写不了、预训练参数下载不了 ----
    out = Path(args.out)
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "_write_test.tmp").write_text("ok", encoding="utf-8")
        (out / "_write_test.tmp").unlink()
    except OSError as e:
        raise SystemExit(f"输出文件夹 {out} 不能写：{e}") from None
    build_model(not args.no_pretrained)
    print(f"样本 {len(rows)} 对：训练 {len(train)}，测试 {len(test)}；设备 {device}；"
          f"{'ImageNet 预训练参数' if not args.no_pretrained else '*** 没有用预训练参数 ***'}；"
          f"{'不做光照补偿' if args.no_gain else '做光照补偿'}；"
          f"输入：{'只看吸后一张图' if args.input == 'after' else '吸前、吸后、两者之差'}", flush=True)
    if device.type == "cpu" and args.device == "auto":
        print("*** 没有找到可用的显卡，用 CPU 训练，会慢很多。有 N 卡时请装带 CUDA 的 PyTorch ***", flush=True)
    labels = [ds.is_lifted(r) for r in rows]
    take = lambda idx, seq: [seq[i] for i in idx]
    all_groups = ds.sheet_groups(rows)
    print(f"  料片：训练 {len({all_groups[i] for i in train})} 片，测试 {len({all_groups[i] for i in test})} 片"
          f"（平均每片 {len(rows) / len(set(all_groups)):.1f} 对）", flush=True)
    if any(not r["before"] for r in rows):
        print("  *** 有的行没有吸前图：这些行只靠料片编号（sheet_id）分组。同一张料片拍的几张图编号必须相同，"
              "不同的日期不能重复使用同一个编号；编号写错时结果会偏好，而且程序查不出来 ***", flush=True)
    groups = take(train, all_groups)
    folds = ds.group_kfold(groups, args.folds, args.seed)
    ds.check_classes(labels, train, test, folds)  # 在读图和训练之前就发现数据不够的情况
    crops = ds.load_crops(rows, roi, ds.roi_image_size(args.roi), fix_gain=not args.no_gain, use_before=use_before)
    print(f"  照片已读完，共 {len(crops)} 对", flush=True)

    # ---- 训练集内部的交叉验证（每个训练样本的分数都来自没见过它的模型），再用全部训练集训练最终的模型给测试集打分 ----
    cv, te, model = cv_then_final(crops, labels, train, test, folds, args, device, args.seed,
                                  say=lambda f, n: print(f"  交叉验证第 {f}/{n} 折完成", flush=True))
    cv_scores = dict(zip((rows[i]["pair_id"] for i in train), cv))
    test_scores = dict(zip((rows[i]["pair_id"] for i in test), te))

    torch.save(model.state_dict(), str(out / f"{name}{args.seed}.pt"))
    path = out / f"{name}{args.seed}_scores.json"
    text = json.dumps({
        "method": f"{name}{args.seed}", "input": args.input, "pretrained": not args.no_pretrained, "test_days": args.test_days,
        "torch": torch.__version__, "device": str(device), "fingerprint": ds.fingerprint(rows, roi, fix_gain=not args.no_gain),
        # 训练用的全部设置：以后能查到这份分数是怎么来的
        "settings": {k: v for k, v in vars(args).items() if k not in ("index", "roi", "out")},
        "train_cv": cv_scores, "test": test_scores,
    }, indent=1)
    # 先写临时文件再改名：中途被打断时不会留下半个分数文件
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    print("分数已保存：", path)
    return path


def run() -> None:
    """命令行入口：清单有问题时只说原因，不打出一长串报错。"""
    try:
        main()
    except (ValueError, ds.pc.PeelCheckError) as e:
        raise SystemExit(f"没有开始训练或训练中断：{e}") from None


if __name__ == "__main__":
    run()
