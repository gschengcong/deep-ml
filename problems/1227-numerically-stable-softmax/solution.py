import torch

def softmax(t, dim):
    """Numerically stable softmax along dim.

    Args:
        t (torch.Tensor): input tensor
        dim (int): dimension along which to apply softmax

    Returns:
        torch.Tensor: tensor of same shape as t; slices along dim sum to 1
    """
    # TODO: subtract max along dim, exp, then normalize
    normalized_t = t - torch.max(t, dim=dim, keepdim=True).values
    exp_t = torch.exp(normalized_t)
    return exp_t/torch.sum(exp_t, dim=dim, keepdim=True)