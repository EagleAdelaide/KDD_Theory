"""Study C, step 2 (GPU): fine-tune one ImageNet checkpoint on the training
split of Camelyon17-WILDS with the recipe fixed in protocol amendment 5, then
write logits and penultimate features of all patches outside the training split.

Usage: python code/camelyon_train.py <model> <dir with images_u8.bin, meta.npz> <out dir>
Writes <out>/<model>.npz (logits, y, split, center, row), <out>/<model>__penultimate.npy
(float16) and <out>/<model>.json (recipe, accuracies, timing).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv

SEED, EPOCHS, BATCH, LR, WD = 20270301, 2, 256, 1e-4, 0.01
MODELS = ["resnet50_v1", "resnet50_v2", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_t"]


def build(name):
    if name == "resnet50_v1":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m, m.fc
    if name == "resnet50_v2":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m, m.fc
    if name == "densenet121":
        m = tv.densenet121(weights=tv.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, 2)
        return m, m.classifier
    if name == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        return m, m.classifier[1]
    if name == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 2)
        return m, m.classifier[2]
    if name == "swin_t":
        m = tv.swin_t(weights=tv.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, 2)
        return m, m.head
    raise ValueError(name)


def main(name, data, out):
    t0 = time.time()
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = np.load(data / "meta.npz")
    n = int(meta["n"])
    y_all, split = meta["y"], meta["split"]
    dev = torch.device("cuda")
    img = torch.from_numpy(np.fromfile(data / "images_u8.bin", dtype=np.uint8).reshape(n, 96, 96, 3)).to(dev)
    y = torch.from_numpy(y_all).to(dev)
    tr = torch.from_numpy(np.flatnonzero(split == 0)).to(dev)
    rest = np.flatnonzero(split != 0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(ix, train):
        x = img[ix].permute(0, 3, 1, 2).float().div_(255)
        if train:
            flip = torch.rand(len(ix), device=dev) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            flip = torch.rand(len(ix), device=dev) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(2), x)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), (2, 3))
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last)

    torch.manual_seed(SEED)
    model, head = build(name)
    model = model.to(dev).to(memory_format=torch.channels_last)
    feats = {}
    head.register_forward_hook(lambda mod, inp, outp: feats.__setitem__("x", inp[0].detach()))
    steps = (len(tr) // BATCH) * EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.cuda.amp.GradScaler()
    lossf = nn.CrossEntropyLoss()
    step, losses = 0, []
    for ep in range(EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(len(tr) // BATCH):
            ix = perm[i * BATCH:(i + 1) * BATCH]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(prep(ix, True)), y[ix])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(float(loss))
            if step % 200 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {np.mean(losses[-200:]):.4f} {time.time() - t0:.0f}s", flush=True)
    t_train = time.time() - t0
    model.eval()
    logits, pen = [], []
    with torch.no_grad():
        for a in range(0, len(rest), 1024):
            ix = torch.from_numpy(rest[a:a + 1024]).to(dev)
            z = model(prep(ix, False))          # full precision, so that confidences are not quantised
            logits.append(z.float().cpu().numpy())
            pen.append(feats["x"].float().cpu().numpy().astype(np.float16))
    logits = np.concatenate(logits)
    pred = logits.argmax(1)
    acc = {str(s): float((pred == y_all[rest])[split[rest] == s].mean()) for s in (1, 3, 2)}
    np.savez(out / f"{name}.npz", logits=logits, y=y_all[rest], split=split[rest], center=meta["center"][rest], row=rest)
    np.save(out / f"{name}__penultimate.npy", np.concatenate(pen))
    info = dict(model=name, seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR, weight_decay=WD, steps=step,
                final_train_loss=float(np.mean(losses[-200:])), acc_heldout_source=acc["1"],
                acc_hospital1=acc["3"], acc_hospital2=acc["2"], seconds_train=t_train,
                seconds_total=time.time() - t0, gpu=torch.cuda.get_device_name(0))
    (out / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
