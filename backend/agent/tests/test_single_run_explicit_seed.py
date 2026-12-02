"""Regression: a single run controls count, not the user's chosen seed."""
from researchclaw import single_run
from researchclaw.pipeline.codegen.system_prompt import build_system_prompt, build_user_message
from researchclaw.pipeline.codegen.types import CodegenContext
import pytest

@pytest.mark.parametrize('seed', [20261113, 7, 0])
def test_single_run_codegen_preserves_frozen_seed(seed):
    context = CodegenContext(
        topic=f'Fixed protocol seed={seed}',
        exp_plan=f'shared_training:\n  seed: {seed}\n  epochs: 1\n',
        metric='primary_metric', metric_direction='minimize',
        time_budget_sec=259200, mode='sandbox',
    )
    rendered = single_run.apply(build_system_prompt(context), True, append_policy=True)
    rendered += single_run.apply(build_user_message(context), True, append_policy=True)
    assert f'seed={seed}' in rendered or f'seed: {seed}' in rendered
    assert 'exactly once with seed 42' not in rendered
    assert 'Use 3 seeds (42, 123, 456)' not in rendered
    assert 'Use 3 random seeds (42, 123, 456)' not in rendered
    assert 'Preserve the seed explicitly specified by the user or frozen experiment plan' in rendered

def test_one_run_does_not_rewrite_other_seed_constraints():
    protocol = 'Required seed=20261113; no extra seeds; full train split; fixed final epoch.'
    assert single_run.apply(protocol, True) == protocol

def test_multiple_runs_keep_their_original_seed_policy():
    protocol = '- Use 3 seeds (42, 123, 456) for statistical robustness'
    assert single_run.apply(protocol, False, append_policy=True) == protocol
