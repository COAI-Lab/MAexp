"""Trust-region actor updates with explicit snapshots and disjoint critic SGD.

The update operates on one learner model. Distributed multi-tower TRPO is
deliberately rejected by the runner instead of using a tower-local gradient.
"""
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def surrogate_objective(ratio, advantages):
    if ratio.shape != advantages.shape or ratio.ndim != 1:
        raise ValueError('TRPO requires one joint action log-probability per sample')
    return (ratio * advantages).mean()


def flat_grad(value, parameters, create_graph=False):
    grads = torch.autograd.grad(value, parameters, create_graph=create_graph,
                                retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(parameters, grads)])


def trust_region_step(parameters, evaluate, kl_threshold, accept_ratio, damping,
                      cg_steps, backtrack_steps):
    """Maximize evaluate()[0], subject to mean KL evaluate()[1] <= threshold."""
    parameters = list(parameters)
    snapshot = parameters_to_vector(parameters).detach().clone()
    objective, kl = evaluate()
    initial = float(objective.detach())
    gradient = flat_grad(objective, parameters).detach()
    stats = dict(accepted=False, kl=float(kl.detach()), objective=initial, improvement=0.)
    if not torch.isfinite(gradient).all() or not torch.isfinite(objective) or not torch.isfinite(kl):
        raise ValueError('Non-finite TRPO objective, KL or gradient')
    if gradient.norm() < 1e-12:
        return stats
    kl_gradient = flat_grad(kl, parameters, create_graph=True)

    def fisher(vector):
        product = (kl_gradient * vector).sum()
        curvature = flat_grad(product, parameters).detach() if product.requires_grad else torch.zeros_like(vector)
        return curvature + damping * vector

    direction = torch.zeros_like(gradient)
    residual = gradient.clone()
    conjugate = residual.clone()
    squared = residual.dot(residual)
    for _ in range(cg_steps):
        product = fisher(conjugate)
        denominator = conjugate.dot(product)
        if not torch.isfinite(denominator) or denominator <= 0:
            break
        alpha = squared / denominator
        direction += alpha * conjugate
        residual -= alpha * product
        new_squared = residual.dot(residual)
        if new_squared < 1e-12:
            break
        conjugate = residual + new_squared / squared * conjugate
        squared = new_squared
    curvature = direction.dot(fisher(direction))
    if not torch.isfinite(curvature) or curvature <= 0:
        return stats
    full_step = direction * torch.sqrt(2. * kl_threshold / curvature)
    expected = float(gradient.dot(full_step))
    accepted = False
    try:
        for index in range(backtrack_steps):
            fraction = .5 ** index
            with torch.no_grad():
                vector_to_parameters(snapshot + fraction * full_step, parameters)
                candidate, candidate_kl = evaluate()
            improvement = float(candidate) - initial
            if (torch.isfinite(candidate) and torch.isfinite(candidate_kl) and
                    float(candidate_kl) <= kl_threshold and improvement > 0 and
                    improvement >= accept_ratio * expected * fraction):
                accepted = True
                stats.update(accepted=True, kl=float(candidate_kl), objective=float(candidate), improvement=improvement)
                break
    finally:
        if not accepted:
            with torch.no_grad():
                vector_to_parameters(snapshot, parameters)
    return stats


def learn_trpo(policy, batch):
    model = policy.model
    model.train()
    train = policy._lazy_tensor_dict(batch)
    options = model.custom_config['algorithm_params']
    advantages = train['advantages'].float()
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    # Both KL and surrogate refer to the actual behavior policy. There is
    # exactly one update on the entire shared-policy batch per iteration.
    previous = policy.dist_class(train['action_dist_inputs'].detach(), model)

    def evaluate():
        logits, _ = model(train)
        distribution = policy.dist_class(logits, model)
        ratio = torch.exp(distribution.logp(train['actions']) - train['action_logp'])
        objective = surrogate_objective(ratio, advantages)
        objective = objective + policy.config['entropy_coeff'] * distribution.entropy().mean()
        return objective, previous.kl(distribution).mean()

    stats = trust_region_step(model.actor_parameters(), evaluate,
        **{key: value for key, value in options.items() if key != 'critic_lr'})
    # Recompute after the actor update. TRPO model critics detach actor features.
    if model.critic_family == 'CC':
        values = model.central_value_function(train['state'])
    else:
        model(train)
        values = model.value_function()
    loss = policy.config['vf_loss_coeff'] * (values - train['value_targets']).square().mean()
    parameters = model.critic_parameters()
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)
    if not torch.isfinite(loss) or any(g is not None and not torch.isfinite(g).all() for g in grads):
        raise ValueError('Non-finite TRPO critic loss or gradient')
    norm = torch.sqrt(sum(g.square().sum() for g in grads if g is not None))
    scale = min(1., policy.config['grad_clip'] / (float(norm) + 1e-8))
    with torch.no_grad():
        for parameter, gradient in zip(parameters, grads):
            if gradient is not None:
                parameter.add_(gradient, alpha=-options['critic_lr'] * scale)
    stats.update(vf_loss=float(loss.detach()), cur_lr=options['critic_lr'])
    policy.num_grad_updates = getattr(policy, 'num_grad_updates', 0) + 1
    return {'learner_stats': stats}
