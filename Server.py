
def serverAggregation(localBeta):
    sum = 0
    # print(len(localBeta))

    for ele in localBeta:
        sum = sum + ele
    sum = sum / len(localBeta)
    return sum
import numpy as np
def serverAggregation1(localBeta,v):
    sum = 0
    s = np.sum(v)
    n = 0
    # print(len(localBeta))
    for ele in localBeta:
        bizhi = v[n]/s
        m = ele * bizhi
        sum = sum + m
        n = n+1
    sum = sum / 56
    return sum




def calculate_confidence(predictions):

    predictions = np.asarray(predictions)   # 防止 np.matrix

    return np.max(predictions, axis=1)

def calculate_entropy(predictions):
    """
    计算每个客户端预测的熵，用于表示不确定性。
    :param predictions: 软预测结果，shape: (num_samples, num_classes)
    :return: 每个样本的熵
    """
    # 计算每个样本的熵
    return np.sum(predictions * np.log(predictions + 1e-10), axis=1) * -1  # 避免log(0)错误

def serverAggregation_with_confidence(local_predictions):
    """
    根据每个客户端的平均置信度来加权聚合预测结果。
    :param local_predictions: 所有客户端的预测结果列表，prePub 是一个列表，包含每个客户端的软预测结果
    :return: 加权聚合后的预测结果
    """
    num_clients = len(local_predictions)  # 客户端数量
    num_samples = local_predictions[0].shape[0]  # 每个客户端的预测样本数量
    num_classes = local_predictions[0].shape[1]  # 类别数量

    # 计算每个客户端的平均置信度
    client_confidences = []
    for i in range(num_clients):
        confidences = calculate_confidence(local_predictions[i])  # 计算每个客户端的预测置信度
        mean_confidence = np.mean(confidences)  # 计算平均置信度
        client_confidences.append(mean_confidence)

    # 归一化每个客户端的置信度，以便作为权重
    total_confidence = np.sum(client_confidences)
    client_weights = np.array(client_confidences) / total_confidence  # 权重是平均置信度的归一化

    # 输出每个客户端的权重
    for i in range(num_clients):
        print(f"客户端 {i + 1} 的权重: {client_weights[i]:.4f}")

    # 根据权重进行加权平均
    weighted_predictions = np.zeros_like(local_predictions[0])  # 用于存储加权后的预测结果
    for i in range(num_clients):
        weighted_predictions += local_predictions[i] * client_weights[i]

    return weighted_predictions  # 返回加权平均的预测结果


def serverAggregation_with_confidence1(local_predictions, alpha=2):
    """
    根据每个客户端的平均置信度来加权聚合预测结果，同时放大置信度间的差异。
    :param local_predictions: 所有客户端的预测结果列表，包含每个客户端的软预测结果
    :param alpha: 放大置信度差异的超参数
    :return: 加权聚合后的预测结果
    """
    num_clients = len(local_predictions)  # 客户端数量
    num_samples = local_predictions[0].shape[0]  # 每个客户端的预测样本数量
    num_classes = local_predictions[0].shape[1]  # 类别数量

    # 计算每个客户端的平均置信度
    client_confidences = []
    for i in range(num_clients):
        confidences = calculate_confidence(local_predictions[i])  # 计算每个客户端的预测置信度
        mean_confidence = np.mean(confidences)  # 计算平均置信度
        client_confidences.append(mean_confidence)

    # 归一化每个客户端的置信度，以便作为权重，增加置信度之间的差异
    # 使用指数函数放大置信度差异
    total_confidence = np.sum(np.exp(np.array(client_confidences) * alpha))  # 使用指数放大差异
    client_weights = np.exp(np.array(client_confidences) * alpha) / total_confidence  # 权重是放大后的置信度的归一化

    # 输出每个客户端的权重
    for i in range(num_clients):
        print(f"客户端 {i + 1} 的权重: {client_weights[i]:.4f}")

    # 根据权重进行加权平均
    weighted_predictions = np.zeros_like(local_predictions[0])  # 用于存储加权后的预测结果
    for i in range(num_clients):
        weighted_predictions += local_predictions[i] * client_weights[i]

    return weighted_predictions  # 返回加权平均的预测结果


def serverAggregation_with_confidence2(local_predictions, true_labels, alpha=2):

    true_labels = np.asarray(true_labels).reshape(-1)

    num_clients = len(local_predictions)

    client_confidences = []

    print("\n===== Confidence Analysis (Correct samples ONLY) =====")

    for i in range(num_clients):

        preds = np.asarray(local_predictions[i])

        ################################
        # 1️⃣ 预测类别
        ################################

        pred_labels = np.argmax(preds, axis=1)

        ################################
        # 2️⃣ 找到预测正确样本
        ################################

        correct_mask = (pred_labels == true_labels)

        ################################
        # 3️⃣ 仅取正确样本 soft prediction
        ################################

        correct_preds = preds[correct_mask]

        num_correct = correct_preds.shape[0]

        ################################
        # 4️⃣ 只计算正确样本置信度
        ################################

        if num_correct > 0:

            correct_confidences = np.max(correct_preds, axis=1)
            mean_confidence = np.mean(correct_confidences)

        else:
            # 如果一个都没预测对，置信度设为极小值
            mean_confidence = 1e-12

        client_confidences.append(mean_confidence)

        print(f"Client {i}: correct={num_correct}, mean_conf={mean_confidence:.4f}")

    ################################
    # 5️⃣ 指数放大差异
    ################################

    client_confidences = np.array(client_confidences)

    weights = np.exp(client_confidences * alpha)
    weights = weights / np.sum(weights)

    print("\n===== Client Weights =====")

    for i in range(num_clients):
        print(f"Client {i} weight = {weights[i]:.4f}")

    ################################
    # 6️⃣ 加权聚合
    ################################

    weighted_predictions = np.zeros_like(np.asarray(local_predictions[0]))

    for i in range(num_clients):
        weighted_predictions += np.asarray(local_predictions[i]) * weights[i]

    return weighted_predictions



def calculate_inverse_entropy(predictions, eps=1e-8):
    """
    Calculate the stabilized inverse entropy for each sample.

    Args:
        predictions: Soft predictions, shape (num_samples, num_classes).
        eps: Stability term added to entropy before taking the reciprocal.

    Returns:
        Inverse entropy for each sample.
    """
    predictions = np.asarray(predictions, dtype=np.float64)

    if predictions.ndim != 2:
        raise ValueError("Predictions must be a 2D array.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions contain NaN or Inf.")

    if np.any(predictions < 0):
        raise ValueError("Predictions must be non-negative probabilities.")

    # Normalize each sample's probability distribution.
    row_sums = np.sum(predictions, axis=1, keepdims=True)

    if np.any(row_sums <= 0):
        raise ValueError("Each prediction must have a positive sum.")

    probs = predictions / row_sums

    # Calculate Shannon entropy.
    log_probs = np.zeros_like(probs)
    positive_mask = probs > 0
    log_probs[positive_mask] = np.log(probs[positive_mask])

    entropy_values = -np.sum(probs * log_probs, axis=1)

    # Stabilized inverse entropy.
    inverse_entropy = 1.0 / (entropy_values + eps)

    return inverse_entropy


def serverAggregation_with_inverse_entropy(
        local_predictions, eps=1e-8, return_weights=False):
    """
    Aggregate local soft predictions using stabilized inverse entropy.

    Args:
        local_predictions: List of client soft predictions.
        eps: Stability term for inverse entropy.
        return_weights: Whether to return client aggregation weights.

    Returns:
        Weighted global soft predictions.
        Optionally, normalized client weights.
    """

    if len(local_predictions) == 0:
        raise ValueError("No client predictions provided.")

    predictions = [
        np.asarray(pred, dtype=np.float64)
        for pred in local_predictions
    ]

    reference_shape = predictions[0].shape

    for pred in predictions:
        if pred.ndim != 2 or pred.shape != reference_shape:
            raise ValueError("All client predictions must have the same shape.")

    # 1. Calculate the mean inverse entropy of each client.
    client_confidences = []

    for pred in predictions:
        sample_inverse_entropies = calculate_inverse_entropy(
            pred, eps=eps
        )
        mean_confidence = np.mean(sample_inverse_entropies)
        client_confidences.append(mean_confidence)

    client_confidences = np.asarray(
        client_confidences, dtype=np.float64
    )

    # 2. Normalize confidence scores into aggregation weights.
    client_weights = (
        client_confidences / np.sum(client_confidences)
    )

    # 3. Weighted aggregation.
    weighted_predictions = np.zeros_like(predictions[0])

    for weight, pred in zip(client_weights, predictions):
        # Normalize probabilities consistently before aggregation.
        pred = pred / np.sum(pred, axis=1, keepdims=True)
        weighted_predictions += weight * pred

    # 4. Print client weights.
    print("\n===== Inverse-Entropy Aggregation Weights =====")

    for i, weight in enumerate(client_weights):
        print(f"Client {i + 1}: {weight:.4f}")

    if return_weights:
        return weighted_predictions, client_weights

    # 每个客户端的平均熵和平均逆熵
    for i, pred in enumerate(predictions):
        probs = pred / pred.sum(axis=1, keepdims=True)

        entropy = -np.sum(
            probs * np.log(probs + 1e-12),
            axis=1
        )

        inverse_entropy = 1.0 / (entropy + eps)

        print(
            f"Client {i+1}: "
            f"mean_entropy={np.mean(entropy):.8f}, "
            f"mean_inverse_entropy={np.mean(inverse_entropy):.8f}"
        )
    
    
    
    return weighted_predictions
