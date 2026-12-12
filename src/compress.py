"""Piece 5: distillation into a small student, quantization, and cost measured on this laptop."""
import torch.nn.functional as F

DISTILL_TEMPERATURE = 4.0
DISTILL_ALPHA = 0.7          # weight of the soft-target term; neither value is tuned


def distillation_loss(student_logits, teacher_logits, labels, temperature=DISTILL_TEMPERATURE, alpha=DISTILL_ALPHA):
    """alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T)) + (1 - alpha) * cross-entropy(student, labels).
    The T^2 keeps the soft-target gradients on the same scale as the hard-label ones (Hinton et al., 2015)."""
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1), F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean")
    return alpha * temperature ** 2 * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)
