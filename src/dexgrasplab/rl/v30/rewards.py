"""V30 quadratic force shaping in raw newtons."""


def quadratic_mass_conditioned_force_cost(
    env,
    contact_floor_n=2.5,
    load_multiplier=6.0,
    friction_coefficient=1.0,
    cost_per_newton_squared=0.002,
    maximum_cost_per_s=4.0,
):
    state = env._a2d_grasp_reward
    budget_n = contact_floor_n + load_multiplier * env._a2d_target_mass_kg * 9.81 / friction_coefficient
    excess_n = (state.force.sum(-1) - budget_n).clamp_min(0.0)
    state.force_budget_n = budget_n
    state.force_excess_n = excess_n
    return (cost_per_newton_squared * excess_n.square()).clamp_max(maximum_cost_per_s)


def contact_acquisition_and_retention(env, contact_threshold_n=0.5, target_height_m=0.04):
    state = env._a2d_grasp_reward
    hand = env.action_manager.get_term("hand")
    carrying = env.episode_length_buf >= hand.cfg.lift_start_step
    mask = env._a2d_required_finger_mask > 0.5
    required = (mask.sum(-1) * env._a2d_minimum_contact_fraction).clamp_min(1.0)
    soft_coverage = ((state.force / contact_threshold_n).clamp(0.0, 1.0) * mask).sum(-1)
    soft_coverage = (soft_coverage / required).clamp_max(1.0)
    touches = state.force >= contact_threshold_n
    allowed = ~(touches & ~mask).any(-1) & env._a2d_success_inactive_valid
    lift_fraction = (state.height / target_height_m).clamp(0.0, 1.0)
    retention = carrying * state.grasp_ready * lift_fraction * soft_coverage * allowed
    return state.contact_reward + retention
