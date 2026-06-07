# =====================================================================
# 01_pipeline_rules_only.py
# =====================================================================
#
# A tiny, dependency-free version of the MiniTwinLab pipeline. It does
# the same steps as the full project, but with the simplest possible
# code, so the whole flow fits on one page and is easy to follow.
#
# Run it with: python tutorial/01_pipeline_rules_only.py
# It needs nothing installed: no torch, no sklearn, no internet. The only
# imports are "random" (to make a toy cohort) and "math" (for one sigmoid).
#
# The full project replaces a few of these simple pieces with real models:
#   the hand-written scoring rules  -> trained models (a random forest,
#                                      a temporal transformer, and a
#                                      multimodal cross-attention network)
#   the single number per modality  -> learned encoders over real vectors
#                                      (labs, pathology, imaging, and so on)
# The shape of the pipeline is identical. This file is the place to
# understand the logic before reading the model-based version.
#
# The one lesson to take away: a rule that can see the whole trajectory
# (in particular the worst point the patient reached) beats a rule that
# only sees a snapshot or an average. That is exactly why the sequence
# models in the full project beat the bag-of-features baseline.
#
# Synthetic data only. Not for clinical use.
# =====================================================================

import math
import random

# Modalities, in a fixed order. labs, pathology and imaging are numbers.
# genomics is a single static risk flag. text is a short phrase per visit.
CONTINUOUS = ["labs", "pathology", "imaging"]
MODALITIES = ["labs", "pathology", "imaging", "genomics", "text"]

# How noisy each continuous modality is as a readout of the hidden severity.
# Imaging is the cleanest on purpose, so it is the most trustworthy signal.
NOISE = {"labs": 0.12, "pathology": 0.09, "imaging": 0.05}

# Three offsets that shift the toy "logits" so the cohort is roughly balanced
# and the two rules cross the 0.5 mark in a sensible place. In the full project
# these are not constants, they are learned from data.
LABEL_BIAS = -0.85       # controls how many patients end up positive
SNAPSHOT_BIAS = -1.80    # decision offset for the snapshot rule
TRAJECTORY_BIAS = -2.40  # decision offset for the trajectory rule


# ---------------------------------------------------------------------
# A small helper: keep a number inside the [0, 1] range
# ---------------------------------------------------------------------
def clamp01(x):
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------
# Generate one synthetic patient
# ---------------------------------------------------------------------
# Every patient has a hidden "severity" that drifts over time. We never
# show that hidden number to the rules. Instead each visit records a few
# noisy readouts of it. Which modalities show up is informative: imaging
# is ordered more often when the patient is sicker, and genomics is
# measured once at the first visit and then left alone.
def make_patient(pid):
    # The "spike" patients are the interesting case, so we draw more of them.
    # They get worse, peak somewhere in the middle, then recover. Their worst
    # point is buried in the middle of the trajectory, which is exactly where a
    # snapshot (last value) or an average cannot find it.
    archetype = random.choices(
        ["spike", "progressor", "stable_low", "stable_high"],
        weights=[0.42, 0.25, 0.20, 0.13],
    )[0]

    if archetype == "progressor":      # starts low, keeps getting worse
        severity = random.uniform(0.15, 0.35)
        up, down, turn = random.uniform(0.06, 0.10), 0.0, 999
        risk_gene = 1 if random.random() < 0.7 else 0
    elif archetype == "spike":         # rises to a mid peak, then comes back down
        severity = random.uniform(0.16, 0.30)
        up, down = random.uniform(0.13, 0.19), random.uniform(0.13, 0.19)
        turn = -1  # set to the midpoint once we know the number of visits
        risk_gene = 1 if random.random() < 0.5 else 0
    elif archetype == "stable_high":   # stays high
        severity = random.uniform(0.55, 0.75)
        up, down, turn = random.uniform(-0.02, 0.02), 0.0, 999
        risk_gene = 1 if random.random() < 0.6 else 0
    else:                              # stable_low: stays low
        severity = random.uniform(0.10, 0.30)
        up, down, turn = random.uniform(-0.02, 0.02), 0.0, 999
        risk_gene = 1 if random.random() < 0.15 else 0

    n_visits = random.randint(5, 8)
    if archetype == "spike":
        turn = n_visits // 2  # rise until here, then fall

    day = 0
    visits = []
    severities = []
    for v in range(n_visits):
        # The first visit records the starting severity as is. Later visits
        # drift: spike patients rise until the turn, then fall, while the other
        # archetypes just keep their single trend.
        if v > 0:
            move = up if v <= turn else -down
            severity = clamp01(severity + move + random.uniform(-0.03, 0.03))
        severities.append(severity)

        # Visit gaps are shorter when the patient is sicker (informative timing).
        gap = int(60 * (1.0 - 0.5 * severity) + random.uniform(0, 20))
        day += gap if v > 0 else 0

        # Noisy continuous readouts, only for the modalities present this visit.
        readouts = {}
        readouts["labs"] = clamp01(severity + random.gauss(0, NOISE["labs"]))
        # Imaging present more often when sicker; pathology and text are patchy.
        if random.random() < 0.35 + 0.5 * severity:
            readouts["imaging"] = clamp01(severity + random.gauss(0, NOISE["imaging"]))
        if random.random() < 0.5:
            readouts["pathology"] = clamp01(severity + random.gauss(0, NOISE["pathology"]))

        # The note is a phrase chosen by how severe things look this visit.
        if random.random() < 0.6:
            if severity < 0.34:
                text = "stable findings"
            elif severity < 0.66:
                text = "mild progression"
            else:
                text = "significant progression"
        else:
            text = None

        visits.append({
            "day": day,
            "readouts": readouts,            # present continuous modalities only
            "genomics": risk_gene if v == 0 else None,  # measured once, at visit 0
            "text": text,
        })

    # The label is built from the trajectory, and the dominant piece is the
    # PEAK severity (the worst point reached). A model that only sees the last
    # value or the average cannot reconstruct that peak, which is the whole point.
    peak = max(severities)
    trend = severities[-1] - severities[0]
    points = LABEL_BIAS + 4.0 * (peak - 0.55) + 0.8 * trend + 0.6 * risk_gene
    label = 1 if random.random() < sigmoid(points) else 0

    return {
        "id": pid,
        "archetype": archetype,
        "visits": visits,
        "label": label,
        "_severities": severities,  # kept only so we can print the truth later
    }


# ---------------------------------------------------------------------
# The sigmoid: map any number to a probability between 0 and 1
# ---------------------------------------------------------------------
# Large positive points approach 1, large negative approach 0. This is the
# same final step the neural networks in the full project use.
def sigmoid(points):
    return 1.0 / (1.0 + math.exp(-points))


# ---------------------------------------------------------------------
# A small helper used by both rules: combine the present continuous
# readouts at one visit into a single severity estimate
# ---------------------------------------------------------------------
# This is the toy stand-in for "fusing modalities". We just average the
# numbers that are present. "exclude" lets us blank one modality so we can
# measure how much it mattered later (the occlusion test).
def visit_estimate(visit, exclude=None):
    values = [
        visit["readouts"][m]
        for m in CONTINUOUS
        if m in visit["readouts"] and m != exclude
    ]
    if not values:
        return 0.0
    return sum(values) / len(values)


# ---------------------------------------------------------------------
# Model 1 (snapshot rule): the bag-of-features baseline analog
# ---------------------------------------------------------------------
# It only looks at the last visit and the average across visits. It has no
# idea there was an earlier peak. In the full project this is the random
# forest fed mean and last values.
def snapshot_score(patient):
    estimates = [visit_estimate(v) for v in patient["visits"]]
    last = estimates[-1]
    mean = sum(estimates) / len(estimates)
    gene = patient["visits"][0]["genomics"] or 0
    points = SNAPSHOT_BIAS + 2.2 * last + 1.0 * mean + 0.6 * gene
    return sigmoid(points)


# ---------------------------------------------------------------------
# Model 2 (trajectory rule): the sequence model analog
# ---------------------------------------------------------------------
# It looks at the peak (worst point) and the trend across visits, plus the
# static gene and whether any note flagged significant progression. In the
# full project this is the temporal transformer and the cross-attention
# model, which can attend to the worst visit instead of averaging it away.
def trajectory_score(patient, exclude=None):
    estimates = [visit_estimate(v, exclude) for v in patient["visits"]]
    peak = max(estimates)
    trend = estimates[-1] - estimates[0]
    gene = 0 if exclude == "genomics" else (patient["visits"][0]["genomics"] or 0)
    flagged = 0
    if exclude != "text":
        flagged = 1 if any(v["text"] == "significant progression" for v in patient["visits"]) else 0
    points = TRAJECTORY_BIAS + 3.0 * peak + 1.0 * trend + 0.6 * gene + 0.3 * flagged
    return sigmoid(points)


# ---------------------------------------------------------------------
# Two simple metrics, written out by hand
# ---------------------------------------------------------------------
# Accuracy: how often a 0.5 cut on the score matches the true label.
def accuracy(scores, labels):
    correct = sum(1 for s, y in zip(scores, labels) if (s >= 0.5) == (y == 1))
    return correct / len(labels)


# AUROC: the chance that a random positive patient scores higher than a
# random negative one. We just compare every positive against every
# negative. This is the main ranking metric in the full project too.
def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


# ---------------------------------------------------------------------
# Explain one patient: which modality mattered most (occlusion)
# ---------------------------------------------------------------------
# Blank one modality, score again, and see how much the prediction moved.
# A big move means that modality was carrying a lot of the signal. The full
# project does the same thing and calls it occlusion attribution.
def explain(patient):
    base = trajectory_score(patient)
    rows = []
    for m in MODALITIES:
        rows.append((m, base - trajectory_score(patient, exclude=m)))
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    return base, rows


# ---------------------------------------------------------------------
# Run the whole thing
# ---------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(0)

    print("=" * 60)
    print(" MiniTwinLab tutorial 1: rules only")
    print("=" * 60)

    # 1. Make a small cohort, then split it into train and test.
    #    (The rules here are fixed, so there is nothing to train. The split
    #     is only here to mirror the real pipeline and to score on data the
    #     rules were not tuned on.)
    cohort = [make_patient(i) for i in range(300)]
    test = cohort[210:]  # last 90 patients
    prevalence = sum(p["label"] for p in cohort) / len(cohort)
    print(f"\nGenerated {len(cohort)} synthetic patients "
          f"(test set {len(test)}), label prevalence {prevalence:.2f}")

    # 2. Score the test patients with both rules.
    labels = [p["label"] for p in test]
    snap = [snapshot_score(p) for p in test]
    traj = [trajectory_score(p) for p in test]

    # 3. The ablation: compare the snapshot rule against the trajectory rule.
    print("\nAblation on the test set:")
    print(f"  {'rule':<26}{'accuracy':>10}{'AUROC':>9}")
    print(f"  {'snapshot (baseline analog)':<26}{accuracy(snap, labels):>10.3f}{auroc(snap, labels):>9.3f}")
    print(f"  {'trajectory (model analog)':<26}{accuracy(traj, labels):>10.3f}{auroc(traj, labels):>9.3f}")
    print("  The trajectory rule wins on AUROC because it can see the peak that")
    print("  the snapshot rule averages away. The gap comes almost entirely from")
    print("  the 'spike' patients, who get worse, peak in the middle, then recover:")
    print("  their last value and their average both look mild, but their worst")
    print("  point was not. AUROC is the headline number in the full project for")
    print("  the same reason, since it scores ranking rather than a single cutoff.")

    # 4. Look at one patient in detail: the timeline and the explanation.
    #    We prefer a spike patient that the snapshot rule gets wrong but the
    #    trajectory rule gets right, since that is the whole point in one case.
    def is_vivid(p):
        return (p["archetype"] == "spike" and p["label"] == 1
                and snapshot_score(p) < 0.5 <= trajectory_score(p))
    example = next((p for p in test if is_vivid(p)),
                   next((p for p in test if p["archetype"] == "spike"), test[0]))
    print(f"\nExample patient {example['id']} "
          f"(true archetype: {example['archetype']}, true label: {example['label']}):")
    print(f"  {'day':>5}  {'severity':>8}  modalities present")
    for v, sev in zip(example["visits"], example["_severities"]):
        present = [m for m in CONTINUOUS if m in v["readouts"]]
        if v["genomics"] is not None:
            present.append("genomics")
        if v["text"]:
            present.append("text")
        print(f"  {v['day']:>5}  {sev:>8.2f}  {', '.join(present)}")

    base, rows = explain(example)
    print(f"\n  Trajectory rule risk: {base:.0%}")
    print("  Why? (how much blanking each modality changes the risk)")
    for m, contribution in rows:
        if abs(contribution) < 1e-9:
            arrow = "no effect"
            print(f"    {m:<10} {arrow}")
        else:
            arrow = "lowers" if contribution > 0 else "raises"
            print(f"    {m:<10} {arrow} risk by {abs(contribution):.0%} when removed")
