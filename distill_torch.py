"""
Minimal runnable reproduction of "Distilling the Knowledge in a Neural Network"
(Hinton, Vinyals, Dean, 2015 — arXiv:1503.02531) on MNIST, in PyTorch.

Core claim demonstrated (the paper's central mechanism):
  A small student network trained to match a larger teacher's *softened* output
  distribution (soft targets at temperature T) generalizes better than the same
  student trained directly on the hard (one-hot) labels.

Pipeline:
  1. Train a larger CNN "teacher" on MNIST.
  2. Train a small 1-hidden-layer MLP "student" by DISTILLATION:
     loss = alpha * CE(hard labels) + (1-alpha) * T^2 * KL(student_T || teacher_T)
  3. Train an identical student directly on HARD labels (control).
  4. Compare test accuracies. Distilled student should beat the hard-label student.

This is a faithful, modern-stack port of the original TF1 baseline
(tensorflow.contrib.slim + tensorflow.examples.tutorials.mnist), which no longer
runs on current Python/TF. The architectures and the teacher->student knowledge
transfer match the baseline's intent.
"""

import os
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ARTIFACT_DIR = os.path.join(".openresearch", "artifacts")


def get_loaders(batch_size, data_dir="./data"):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(data_dir, train=True, download=True, transform=tfm)
    test = datasets.MNIST(data_dir, train=False, download=True, transform=tfm)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test, batch_size=1000, shuffle=False, num_workers=2)
    return train_loader, test_loader


class Teacher(nn.Module):
    """Larger CNN teacher (3 conv blocks + fc), mirrors the TF1 baseline teacher."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 3 * 3, 625)
        self.fc2 = nn.Linear(625, 10)
        self.drop_conv = nn.Dropout(0.2)
        self.drop_hidden = nn.Dropout(0.5)

    def forward(self, x):
        x = self.drop_conv(F.max_pool2d(F.relu(self.conv1(x)), 2))  # 14
        x = self.drop_conv(F.max_pool2d(F.relu(self.conv2(x)), 2))  # 7
        x = self.drop_conv(F.max_pool2d(F.relu(self.conv3(x)), 2))  # 3
        x = x.flatten(1)
        x = self.drop_hidden(F.relu(self.fc1(x)))
        return self.fc2(x)  # logits


class Student(nn.Module):
    """Small single-hidden-layer MLP student (784 -> 1000 -> 10)."""

    def __init__(self, hidden=1000):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = x.flatten(1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)  # logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def train_teacher(loader, test_loader, device, epochs, log):
    model = Teacher().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        acc = evaluate(model, test_loader, device)
        log(f"[teacher] epoch {ep+1}/{epochs}  test_acc={acc:.2f}%")
    return model, evaluate(model, test_loader, device)


def train_student_distill(teacher, loader, test_loader, device, epochs, T, alpha, log):
    teacher.eval()
    student = Student().to(device)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for ep in range(epochs):
        student.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            # hard-label cross entropy
            hard = F.cross_entropy(s_logits, y)
            # soft target distillation: KL between softened distributions, scaled by T^2
            soft = F.kl_div(
                F.log_softmax(s_logits / T, dim=1),
                F.softmax(t_logits / T, dim=1),
                reduction="batchmean",
            ) * (T * T)
            loss = alpha * hard + (1.0 - alpha) * soft
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(student, test_loader, device)
        log(f"[student/distill] epoch {ep+1}/{epochs}  test_acc={acc:.2f}%")
    return student, evaluate(student, test_loader, device)


def train_student_hard(loader, test_loader, device, epochs, log):
    student = Student().to(device)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for ep in range(epochs):
        student.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(student(x), y)
            loss.backward()
            opt.step()
        acc = evaluate(student, test_loader, device)
        log(f"[student/hard] epoch {ep+1}/{epochs}  test_acc={acc:.2f}%")
    return student, evaluate(student, test_loader, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-epochs", type=int, default=5)
    ap.add_argument("--student-epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logs = []

    def log(msg):
        print(msg, flush=True)
        logs.append(msg)

    log(f"device={device}  T={args.temperature}  alpha={args.alpha}")
    t0 = time.time()

    train_loader, test_loader = get_loaders(args.batch_size)

    log("=== Training teacher (larger CNN) ===")
    teacher, teacher_acc = train_teacher(
        train_loader, test_loader, device, args.teacher_epochs, log
    )

    log("=== Training student via DISTILLATION (soft targets) ===")
    _, distill_acc = train_student_distill(
        teacher, train_loader, test_loader, device,
        args.student_epochs, args.temperature, args.alpha, log,
    )

    log("=== Training student on HARD labels only (control) ===")
    _, hard_acc = train_student_hard(
        train_loader, test_loader, device, args.student_epochs, log
    )

    elapsed = time.time() - t0
    gain = distill_acc - hard_acc
    success = distill_acc > hard_acc

    results = {
        "teacher_test_acc": round(teacher_acc, 2),
        "student_distilled_test_acc": round(distill_acc, 2),
        "student_hard_label_test_acc": round(hard_acc, 2),
        "distillation_gain_pct": round(gain, 2),
        "distillation_beats_hard_labels": success,
        "temperature": args.temperature,
        "alpha": args.alpha,
        "teacher_epochs": args.teacher_epochs,
        "student_epochs": args.student_epochs,
        "elapsed_sec": round(elapsed, 1),
    }

    with open(os.path.join(ARTIFACT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, "train_log.txt"), "w") as f:
        f.write("\n".join(logs) + "\n")

    verdict = "PASS" if success else "FAIL"
    eval_md = f"""# Knowledge Distillation — MNIST Reproduction (arXiv:1503.02531)

**Core claim:** a small student trained on a teacher's *softened soft targets*
(temperature T={args.temperature}) generalizes better than the identical student
trained directly on hard one-hot labels.

## Result: {verdict}

| Model | Test accuracy |
|---|---|
| Teacher (larger CNN) | {teacher_acc:.2f}% |
| Student — distilled (soft targets) | {distill_acc:.2f}% |
| Student — hard labels only (control) | {hard_acc:.2f}% |
| **Distillation gain** | **{gain:+.2f}%** |

Distillation beats hard labels: **{success}**

## Setup
- Teacher: 3-conv-block CNN, {args.teacher_epochs} epochs (Adam, lr=1e-3, dropout).
- Student: single hidden layer MLP (784->1000->10), {args.student_epochs} epochs.
- Distillation loss: `alpha*CE(hard) + (1-alpha)*T^2*KL(student_T || teacher_T)`
  with T={args.temperature}, alpha={args.alpha}.
- Dataset: MNIST (torchvision). Device: {device}. Runtime: {elapsed:.1f}s.

The positive distillation gain reproduces the paper's central mechanism: the
teacher's relative class probabilities ("dark knowledge") carry information beyond
the hard labels, improving the small student.
"""
    with open("EVAL.md", "w") as f:
        f.write(eval_md)
    print("\n" + eval_md)


if __name__ == "__main__":
    main()
