"""Legacy threshold-evasion routine retained for experiment imports."""

import numpy as np

def adaptive_confidence_attack(softPub, hardPub, true_labels,
                               gp,
                               target_acc=0.51,
                               reduce_ratio=0.8):

    attacked_soft = np.asarray(softPub).copy()
    original_soft = np.asarray(gp).copy()
    true_labels = np.asarray(true_labels)

    N, K = attacked_soft.shape
    eps = 1e-12

    ################################
    # ⭐ STEP0：每个 sample 固定 targetclass
    ################################

    sorted_all = np.argsort(original_soft, axis=1)
    target_classes = sorted_all[:, -2]   # per-sample second best

    ################################
    # 当前 accuracy
    ################################

    hard_pred = np.argmax(attacked_soft, axis=1)
    correct_mask = (hard_pred == true_labels)
    acc_base = np.mean(correct_mask)

    print(acc_base, "当前准确率")

    if acc_base <= target_acc:
        return attacked_soft

    ################################
    # STEP1 ⭐ 控制accuracy
    ################################

    correct_indices = np.where(correct_mask)[0]
    target_correct_num = int(target_acc * N)
    num_to_flip = len(correct_indices) - target_correct_num

    if num_to_flip > 0:

        flip_indices = np.random.choice(
            correct_indices,
            size=num_to_flip,
            replace=False
        )

        for idx in flip_indices:

            probs = attacked_soft[idx]

            y = np.argmax(probs)
            t = target_classes[idx]

            probs[y], probs[t] = probs[t], probs[y]

            attacked_soft[idx] = probs

    ################################
    # STEP2 ⭐ 降低confidence（不改变argmax）
    ################################

    hard_pred_after = np.argmax(attacked_soft, axis=1)
    correct_mask_after = (hard_pred_after == true_labels)

    remaining_correct_indices = np.where(correct_mask_after)[0]

    for idx in remaining_correct_indices:

        probs = attacked_soft[idx]

        y = np.argmax(probs)
        t = target_classes[idx]

        p_correct = probs[y]
        p_target = probs[t]

        desired_delta = p_correct * reduce_ratio

        # 保证 target 不超过 argmax
        max_safe_delta = (p_correct - p_target) / 2.0 - eps

        if max_safe_delta <= 0:
            continue

        delta = min(desired_delta, max_safe_delta)

        probs[y] -= delta

        give_target = min(delta, (p_correct - p_target)/2.0)

        probs[t] += give_target

        remain = delta - give_target

        if remain > 0:

            others = [j for j in range(K) if j != y and j != t]

            distribute = remain / len(others)

            for j in others:
                probs[j] += distribute

        attacked_soft[idx] = probs

    ################################
    # STEP3 ⭐ 所有 wrong collapse
    ################################

    hard_pred_after = np.argmax(attacked_soft, axis=1)
    correct_mask_after = (hard_pred_after == true_labels)

    wrong_indices = np.where(~correct_mask_after)[0]

    for idx in wrong_indices:

        t = target_classes[idx]

        new_probs = np.ones(K) * eps
        new_probs[t] = 1.0 - eps * (K - 1)

        attacked_soft[idx] = new_probs

    ################################
    # 最终验证
    ################################

    final_pred = np.argmax(attacked_soft, axis=1)
    final_acc = np.mean(final_pred == true_labels)

    print("攻击后准确率:", final_acc)

    return attacked_soft
