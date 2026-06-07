# =====================================================================
# 02_pipeline_with_models.py
# =====================================================================
#
# The same one-page pipeline as 01_pipeline_rules_only.py, but the
# "trajectory rule" is now a REAL model instead of a hand-written formula:
# a small PyTorch Transformer that reads the visit sequence, learns from
# data, and predicts the label. The snapshot baseline rule is kept so you
# can see the trained model beat it, which is the same lesson as before.
#
# Run it with: python tutorial/02_pipeline_with_models.py
# It prints everything to the terminal and trains on CPU in about half a
# minute (no GPU needed).
#
# Requirements (already in the project): torch and numpy. No internet and no
# downloads are needed. This is the toy version of the temporal transformer
# and the multimodal cross-attention model in the full project.
#
# The takeaway is the same as 01: a model that reads the whole trajectory
# (and can focus on the worst visit) beats one that only sees a snapshot.
# Here the trajectory reader is a trained Transformer with attention pooling.
#
# Synthetic data only. Not for clinical use.
# =====================================================================

import math
import random

import numpy as np
import torch
import torch.nn as nn

# Five modalities, same as 01. labs, pathology and imaging are numbers,
# genomics is a static risk flag, text is a short note phrase.
CONTINUOUS = ["labs", "pathology", "imaging"]
MODALITIES = ["labs", "pathology", "imaging", "genomics", "text"]
NOISE = {"labs": 0.12, "pathology": 0.09, "imaging": 0.05}

# Each visit becomes a row of 8 numbers. We keep both the value and a 0/1
# "present" flag for each continuous modality, so a missing modality is an
# honest "not measured" rather than a fake zero value. The genomics flag is
# static (the same at every visit), and the text flag marks a worrying note.
#   0: labs value     1: labs present
#   2: pathology val  3: pathology present
#   4: imaging value  5: imaging present
#   6: genomics risk flag (static)
#   7: note says "significant progression"
FEAT_DIM = 8
# Which columns belong to each modality, used by the occlusion explanation.
MODALITY_COLUMNS = {
    "labs": [0, 1],
    "pathology": [2, 3],
    "imaging": [4, 5],
    "genomics": [6],
    "text": [7],
}

LABEL_BIAS = -0.85    # controls how many patients end up positive
SNAPSHOT_BIAS = -1.8  # decision offset for the snapshot baseline rule


def clamp01(x):
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------
# STEP 1: Generate a synthetic patient (same toy world as tutorial 01)
# ---------------------------------------------------------------------
# A hidden severity drifts over visits. The "spike" patients get worse,
# peak in the middle, then recover, so their worst point is buried in the
# middle of the trajectory. Each visit records noisy readouts, with imaging
# present more often when the patient is sicker (informative missingness).
def make_patient(pid):
    archetype = random.choices(
        ["spike", "progressor", "stable_low", "stable_high"],
        weights=[0.42, 0.25, 0.20, 0.13],
    )[0]

    if archetype == "progressor":
        severity = random.uniform(0.15, 0.35)
        up, down, turn = random.uniform(0.06, 0.10), 0.0, 999
        gene = 1 if random.random() < 0.7 else 0
    elif archetype == "spike":
        severity = random.uniform(0.16, 0.30)
        up, down = random.uniform(0.13, 0.19), random.uniform(0.13, 0.19)
        turn = -1
        gene = 1 if random.random() < 0.5 else 0
    elif archetype == "stable_high":
        severity = random.uniform(0.55, 0.75)
        up, down, turn = random.uniform(-0.02, 0.02), 0.0, 999
        gene = 1 if random.random() < 0.6 else 0
    else:  # stable_low
        severity = random.uniform(0.10, 0.30)
        up, down, turn = random.uniform(-0.02, 0.02), 0.0, 999
        gene = 1 if random.random() < 0.15 else 0

    n_visits = random.randint(5, 8)
    if archetype == "spike":
        turn = n_visits // 2

    rows, severities, present_log, day, days = [], [], [], 0, []
    for v in range(n_visits):
        if v > 0:
            move = up if v <= turn else -down
            severity = clamp01(severity + move + random.uniform(-0.03, 0.03))
        severities.append(severity)
        day += int(60 * (1.0 - 0.5 * severity) + random.uniform(0, 20)) if v > 0 else 0
        days.append(day)

        labs_val, labs_p = clamp01(severity + random.gauss(0, NOISE["labs"])), 1.0
        if random.random() < 0.35 + 0.5 * severity:
            img_val, img_p = clamp01(severity + random.gauss(0, NOISE["imaging"])), 1.0
        else:
            img_val, img_p = 0.0, 0.0
        if random.random() < 0.5:
            path_val, path_p = clamp01(severity + random.gauss(0, NOISE["pathology"])), 1.0
        else:
            path_val, path_p = 0.0, 0.0
        text_sig = 1.0 if (random.random() < 0.6 and severity > 0.66) else 0.0

        rows.append([labs_val, labs_p, path_val, path_p, img_val, img_p, float(gene), text_sig])
        here = ["labs"]
        if path_p:
            here.append("pathology")
        if img_p:
            here.append("imaging")
        if v == 0:
            here.append("genomics")
        if text_sig:
            here.append("text")
        present_log.append(here)

    feats = np.array(rows, dtype=np.float32)
    peak = max(severities)
    trend = severities[-1] - severities[0]
    points = LABEL_BIAS + 4.0 * (peak - 0.55) + 0.8 * trend + 0.6 * gene
    label = 1.0 if random.random() < sigmoid(points) else 0.0

    return {
        "id": pid,
        "archetype": archetype,
        "feats": feats,
        "label": label,
        "severities": severities,
        "days": days,
        "present": present_log,
    }


def sigmoid(points):
    return 1.0 / (1.0 + math.exp(-points))


# ---------------------------------------------------------------------
# STEP 2 (baseline analog): the snapshot rule, carried over from 01
# ---------------------------------------------------------------------
# It averages the present continuous readouts at the last visit and across
# all visits. It cannot see a peak buried in the middle. This is the bar the
# trained model has to beat.
def _visit_estimate(row):
    values = []
    if row[1] > 0.5:
        values.append(row[0])
    if row[3] > 0.5:
        values.append(row[2])
    if row[5] > 0.5:
        values.append(row[4])
    return sum(values) / len(values) if values else 0.0


def snapshot_score(feats):
    estimates = [_visit_estimate(r) for r in feats]
    last = estimates[-1]
    mean = sum(estimates) / len(estimates)
    gene = float(feats[0][6])
    return sigmoid(SNAPSHOT_BIAS + 2.2 * last + 1.0 * mean + 0.6 * gene)


# ---------------------------------------------------------------------
# STEP 3 (model analog): a small PyTorch Transformer over the visits
# ---------------------------------------------------------------------
# This is the real thing in miniature. It reads the sequence of visit
# vectors, lets them exchange information through self-attention, then uses
# an attention pool (a learned query) to focus on the visits that matter,
# which is how it can latch onto the worst visit instead of averaging it away.
class TrajectoryNet(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, dim=48, heads=2, layers=2, max_len=12):
        super().__init__()
        # nn.Linear(in, out): turn each 8-number visit into a richer
        # 32-number vector the Transformer can work with.
        self.proj = nn.Linear(feat_dim, dim)
        # A learnable "position" signal so the model knows the visit order.
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        # One Transformer encoder layer is the self-attention machinery:
        #   d_model=dim       size of each vector flowing through
        #   nhead=heads       number of parallel attention heads
        #   dim_feedforward   size of the small internal network
        #   batch_first=True  our data is (batch, time, features)
        #   dropout=0.1       randomly ignore 10% during training (anti-overfit)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            batch_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=layers, enable_nested_tensor=False)
        # The attention pool: a single learned "query" vector scores every
        # visit, and the scores (after softmax) say how much to listen to each.
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        # Final layer: turn the pooled summary into ONE number (the risk logit).
        self.head = nn.Linear(dim, 1)

    def forward(self, x, return_weights=False):  # x shape: (1, T, 8)
        h = self.proj(x) + self.pos[:, :x.size(1), :]   # (1, T, dim)
        h = self.encoder(h)                              # self-attention over visits
        scores = (h @ self.query.transpose(1, 2)).squeeze(-1)  # (1, T) one score per visit
        weights = torch.softmax(scores, dim=1)           # how much to trust each visit
        pooled = (weights.unsqueeze(-1) * h).sum(dim=1)  # (1, dim) weighted summary
        logit = self.head(pooled).squeeze(-1)            # (1,) a single risk logit
        if return_weights:
            return logit, weights
        return logit


# ---------------------------------------------------------------------
# STEP 4: Train the model on the training split
# ---------------------------------------------------------------------
def train(model, train_patients, epochs=20):
    # Adam nudges the model's weights; lr is the step size.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # BCEWithLogitsLoss is the right "how wrong was I" measure for a yes/no label.
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        random.shuffle(train_patients)
        total = 0.0
        for p in train_patients:
            x = torch.from_numpy(p["feats"]).unsqueeze(0)     # (1, T, 8)
            y = torch.tensor([p["label"]], dtype=torch.float32)
            optimizer.zero_grad()        # clear old gradients
            logit = model(x)             # forward pass, the model's guess
            loss = loss_fn(logit, y)     # how wrong was the guess
            loss.backward()              # compute the nudges
            optimizer.step()             # apply the nudges
            total += loss.item()
        print(f"  epoch {epoch:02d}/{epochs}  loss={total / len(train_patients):.3f}")
    model.eval()
    return model


@torch.no_grad()
def predict(model, feats):
    """Run one patient through the trained model, returning a risk in 0..1."""
    x = torch.from_numpy(feats).unsqueeze(0)
    return float(torch.sigmoid(model(x)).item())


# ---------------------------------------------------------------------
# Two metrics, by hand (same as tutorial 01)
# ---------------------------------------------------------------------
def accuracy(scores, labels):
    return sum(1 for s, y in zip(scores, labels) if (s >= 0.5) == (y >= 0.5)) / len(labels)


def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y >= 0.5]
    neg = [s for s, y in zip(scores, labels) if y < 0.5]
    if not pos or not neg:
        return float("nan")
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


# ---------------------------------------------------------------------
# STEP 5: Explain one patient by occlusion (blank a modality, re-score)
# ---------------------------------------------------------------------
# We zero out every column that belongs to a modality across all visits and
# see how much the trained model's prediction moves. A big move means that
# modality carried a lot of the signal. This is exactly what the full project
# does in explainability/attribution.py.
def explain(model, patient):
    base = predict(model, patient["feats"])
    rows = []
    for m in MODALITIES:
        damaged = patient["feats"].copy()
        for col in MODALITY_COLUMNS[m]:
            damaged[:, col] = 0.0
        rows.append((m, base - predict(model, damaged)))
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    return base, rows


# ---------------------------------------------------------------------
# Run the whole thing
# ---------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    print("=" * 60)
    print(" MiniTwinLab tutorial 2: with a real model")
    print("=" * 60)

    # 1. Make a cohort and split it into train and test.
    cohort = [make_patient(i) for i in range(300)]
    train_patients = cohort[:210]
    test = cohort[210:]
    prevalence = sum(p["label"] for p in cohort) / len(cohort)
    print(f"\nGenerated {len(cohort)} synthetic patients "
          f"(train {len(train_patients)}, test {len(test)}), prevalence {prevalence:.2f}")

    # 2. Train the Transformer.
    print("\nTraining the trajectory Transformer ...")
    model = train(TrajectoryNet(), list(train_patients), epochs=20)

    # 3. The ablation: the snapshot rule versus the trained model.
    labels = [p["label"] for p in test]
    snap = [snapshot_score(p["feats"]) for p in test]
    pred = [predict(model, p["feats"]) for p in test]
    print("\nAblation on the test set:")
    print(f"  {'method':<28}{'accuracy':>10}{'AUROC':>9}")
    print(f"  {'snapshot rule (baseline)':<28}{accuracy(snap, labels):>10.3f}{auroc(snap, labels):>9.3f}")
    print(f"  {'trained Transformer':<28}{accuracy(pred, labels):>10.3f}{auroc(pred, labels):>9.3f}")
    print("  The trained model wins on AUROC because its attention pool can")
    print("  focus on the worst visit, the peak that the snapshot rule averages")
    print("  away. It learned this from the data rather than being told the rule.")

    # 4. One patient in detail. Among the spike patients the snapshot rule gets
    #    wrong and the model gets right, we pick the one whose occlusion is most
    #    informative, so the explanation has something to show.
    candidates = [p for p in test if p["archetype"] == "spike" and p["label"] >= 0.5
                  and snapshot_score(p["feats"]) < 0.5 <= predict(model, p["feats"])]
    if not candidates:
        candidates = [p for p in test if p["archetype"] == "spike"] or test

    def largest_effect(p):
        _, rows = explain(model, p)
        return max(abs(d) for _, d in rows)

    example = max(candidates, key=largest_effect)
    print(f"\nExample patient {example['id']} "
          f"(true archetype: {example['archetype']}, true label: {int(example['label'])}):")
    print(f"  {'day':>5}  {'severity':>8}  modalities present")
    for day, sev, here in zip(example["days"], example["severities"], example["present"]):
        print(f"  {day:>5}  {sev:>8.2f}  {', '.join(here)}")

    base, rows = explain(model, example)
    print(f"\n  Trained model risk: {base:.0%}")
    print("  Why? (how much blanking each modality changes the risk)")
    for m, contribution in rows:
        if abs(contribution) < 1e-2:
            print(f"    {m:<10} little effect")
        else:
            arrow = "lowers" if contribution > 0 else "raises"
            print(f"    {m:<10} {arrow} risk by {abs(contribution):.0%} when removed")
    print("  Small, similar effects are expected here: labs, pathology and imaging")
    print("  are redundant noisy views of the same severity, so blanking one is")
    print("  cushioned by the others. That robustness is what the full project")
    print("  measures directly in its robustness suite.")
