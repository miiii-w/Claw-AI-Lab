"""Reconcile an explicitly reviewed completed run without launching training.

This is an opt-in recovery for a supervisor which only observed benchmark
optimizers in an evaluation-only relaunch. Original failed evidence is retained.
"""
from __future__ import annotations
import datetime
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

from researchclaw.training.verified_run import file_hash, source_manifest

ALIAS_FAILURE = 'Missing checkpoint matching trained parameters: outputs/model.pt matches none of the trained models:'
COMPLETE_STATUS = 'core_experiments_and_required_diagnostics_complete'


def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def within(root, path):
    root=pathlib.Path(root).resolve();path=pathlib.Path(path).resolve()
    if not path.is_relative_to(root):raise ValueError('Recovery path escapes this project')
    return path


def check_original_report(report):
    errors=report.get('errors',[])
    if (report.get('returncode')!=0 or report.get('smoke') is not False
        or report.get('require_training') is not True
        or len(errors)!=1 or not errors[0].startswith(ALIAS_FAILURE)
        or report.get('results',{}).get('status')!=COMPLETE_STATUS):
        raise ValueError('This recovery only handles the reviewed final-alias observer failure')
    observation=report.get('training',{})
    matches=observation.get('checkpoint_matches',[])
    if (not observation.get('parameter_update_observed') or not observation.get('gpu_process')
        or not matches or any(not row.get('checkpoint') for row in matches)
        or len(matches)!=observation.get('trained_optimizers')):
        raise ValueError('Benchmark optimizers themselves are not all checkpointed')


def check_metrics(actual, expected):
    for key in ['groups','TP','TN','FP','FN','parse_failures','BA','primary_metric','Macro_F1']:
        a,b=actual[key],expected[key]
        if isinstance(a,bool) or not isinstance(a,(float,int)) or not math.isfinite(a):
            raise ValueError('Nonfinite rescored metric: '+key)
        if not math.isclose(a,b,rel_tol=0,abs_tol=1e-12):
            raise ValueError('Saved prediction scores differ: '+key)


def audit(workspace, destination):
    """CPU-only reload and rescore, using the immutable executed implementation."""
    import torch
    torch.set_num_threads(2)
    workspace=pathlib.Path(workspace).resolve();os.chdir(workspace)
    os.environ.pop('SMOKE_TEST',None);sys.path.insert(0,str(workspace))
    spec=importlib.util.spec_from_file_location('completed_original_main',workspace/'main.py')
    api=importlib.util.module_from_spec(spec);sys.modules[spec.name]=api;spec.loader.exec_module(api)
    folder=workspace/'outputs/full';frozen=read(folder/'frozen_final_checkpoints.json')
    results=read(workspace/'results.json');artifacts={}
    def protect(path):
        path=within(workspace,path)
        if not path.is_file() or path.stat().st_size==0:raise ValueError('Missing artifact: '+str(path))
        artifacts[str(path.relative_to(workspace))]=file_hash(path)
        return artifacts[str(path.relative_to(workspace))]
    if results['status']!=COMPLETE_STATUS or results.get('required_diagnostics_incomplete')!=[]:
        raise ValueError('Required experiments or diagnostics are incomplete')
    if frozen['scope']!='full' or frozen['plan_sha256']!=file_hash(workspace/'EXPERIMENT_PLAN.yaml'):
        raise ValueError('Frozen experiment plan differs')
    for name,digest in {**frozen['code_files'],**frozen['metadata_files']}.items():
        if protect(workspace/name)!=digest:raise ValueError('Frozen source or inputs changed: '+name)
    windows_hash=protect(folder/'shared_windows.json')
    truth={r['sample_id']:r for r in api.read_jsonl(api.ROOT/'annotations/targets.jsonl')}
    protected_conditions={};summaries={};recomputed={}
    for condition in api.CONDITIONS:
        info=frozen['conditions'][condition];final=workspace/info['path'];resume=folder/condition/'resume.pt'
        if protect(final)!=info['sha256']:raise ValueError('Final weights differ from pre-test freeze')
        cap=torch.load(final,map_location='cpu',weights_only=False)
        state=torch.load(resume,map_location='cpu',weights_only=False);protect(resume)
        records=read(folder/condition/'training_losses.json');protect(folder/condition/'training_losses.json')
        n=info['steps_planned'];epoch=results['conditions'][condition]
        if not (n==5769==info['steps_completed']==state['cursor']==len(records)==len(state['records'])
                and records==state['records'] and sum(r['groups'] for r in records)==23078
                and epoch['epochs_completed']==epoch['epochs_planned']==1
                and epoch['steps_completed']==epoch['steps_planned']==n
                and cap['condition']==state['condition']==condition
                and cap['base_reference']==state['base_reference']==api.checkpoint_base_reference()
                and state['plan_sha256']==frozen['plan_sha256']
                and state['windows_sha256']==windows_hash
                and cap['numerical_policy']==state['numerical_policy']
                and cap['max_pixels']==state['max_pixels']==frozen['max_pixels']):
            raise ValueError('Formal training budget or checkpoint metadata differs: '+condition)
        if set(cap['model'])!=set(state['model']) or not all(
            torch.equal(v,state['model'][k]) and torch.isfinite(v).all().item() for k,v in cap['model'].items()):
            raise ValueError('Final weights do not exactly equal the last complete trained state')
        opt=state['optimizer']['state'];steps=[float(s['step']) for s in opt.values() if 'step' in s]
        if not steps or min(steps)!=max(steps) or min(steps)!=n or state['scheduler']['last_epoch']!=n:
            raise ValueError('Optimizer or scheduler is incomplete')
        if not all(torch.isfinite(v).all().item() for s in opt.values() for v in s.values() if torch.is_tensor(v)):
            raise ValueError('Nonfinite optimizer state')
        if not all(math.isfinite(r[k]) for r in records for k in ['loss','grad_norm']):
            raise ValueError('Nonfinite formal losses or gradients')
        protected_conditions[condition]={'steps':n,'groups':23078,'final_sha256':info['sha256'],
            'final_equals_complete_resume':True,'optimizer_step':n,'finite':True}
        if condition==api.CONDITIONS[1]:
            alias=torch.load(workspace/'outputs/model.pt',map_location='cpu',weights_only=True)
            if set(alias)!=set(cap['model']) or not all(torch.equal(alias[k],v) for k,v in cap['model'].items()):
                raise ValueError('Deliverable model.pt is not the frozen true-pair final weights')
            protect(workspace/'outputs/model.pt');del alias
        del cap,state,opt
    for split,count in [('val',4528),('test',12394)]:
        inputs=api.read_jsonl(folder/f'evaluation_inputs_{split}.jsonl');expected={r['sample_id'] for r in inputs}
        if len(inputs)!=count or len(expected)!=count:raise ValueError('Frozen evaluation input count differs')
        for condition in api.CONDITIONS+['independent_image','native_five_image']:
            path=(folder/condition/f'{split}_predictions.jsonl' if condition in api.CONDITIONS
                  else folder/f'{condition}_{split}_predictions.jsonl')
            rows=api.read_jsonl(path)
            if len(rows)!=count or {r['sample_id'] for r in rows}!=expected:
                raise ValueError('Incomplete or duplicated prediction identities: '+str(path))
            metric=api.score(rows,truth);check_metrics(metric,results['conditions'][condition][split])
            protect(path);protect(path.with_suffix('.protocol.json'));protect(path.with_suffix('.metrics.json'))
            summaries[f'{condition}/{split}']={'groups':count,'parse_failures':metric['parse_failures']}
            recomputed[f'{condition}/{split}']=metric
    for condition in api.CONDITIONS+['native']:
        for mode in ['core','diagnostics']:
            path=folder/condition/f'independent_{mode}_report.json';report=read(path);protect(path)
            if report['status']!='complete':raise ValueError('Independent evaluator incomplete')
        path=folder/condition/'analyses/reference_position_predictions.jsonl';rows=api.read_jsonl(path)
        if len(rows)!=6400 or len({r['key'] for r in rows})!=6400:
            raise ValueError('Diagnostic predictions incomplete or duplicated')
        protect(path);protect(path.with_name('reference_position_metrics.json'))
    from researchclaw.training.predictions import check_predictions
    predictions=check_predictions(workspace/'outputs',since=0)
    if not predictions['groups'] or predictions['unreadable'] or predictions['degenerate']:
        raise ValueError('Prediction artifact integrity failed: '+str(predictions['unreadable']+predictions['degenerate'])[:600])
    protect(workspace/'results.json');protect(folder/'frozen_final_checkpoints.json')
    result={'verified':True,'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'verification_device':'cpu','new_training_updates':0,'new_inference_calls':0,
        'conditions':protected_conditions,'prediction_tables':summaries,'rescored_metrics':recomputed,
        'diagnostic_predictions_per_model':6400,'predictions':predictions,'artifacts':artifacts}
    write(destination,result)
    print(json.dumps({'verified':True,'conditions':len(protected_conditions),'tables':len(summaries),'audit':str(destination)}))


def try_recover(stage_dir,run_dir,experiment_dir,config,session):
    request_path=stage_dir/'completed_recovery_request.json'
    if not request_path.is_file():return None
    from researchclaw.pipeline.executor import StageResult
    from researchclaw.pipeline.stages import Stage,StageStatus
    from researchclaw.pipeline.candidate import same_candidate_workspace
    from researchclaw.pipeline.experiment_run.runtime import ExperimentRunRuntime
    from researchclaw.training.verified_run import create_receipt,validate_receipt
    request=read(request_path);workspace=within(stage_dir,request['workspace'])
    report_path=within(stage_dir,request['original_report']);original=read(report_path)
    if file_hash(report_path)!=request['original_report_sha256']:raise ValueError('Original supervised evidence changed')
    check_original_report(original)
    if not same_candidate_workspace(run_dir,workspace):raise ValueError('Completed candidate differs')
    if source_manifest(workspace)!=source_manifest(experiment_dir) or source_manifest(workspace)!=original['source_manifest']:
        raise ValueError('Executed source changed; recovery cannot adopt another implementation')
    history=[]
    prior=ExperimentRunRuntime._prior_training(stage_dir,workspace) or {'prior_optimizer_steps':0,'evidence':[]}
    from researchclaw.training.execution import observed_updates
    for path in (stage_dir/'runs').rglob('execution_report.json'):
        value=read(path)
        if value.get('workspace')==str(workspace) and not value.get('smoke'):
            n=observed_updates(path.parent)
            if n:history.append({'report':str(path.relative_to(stage_dir)),'optimizer_steps':n})
    observed=prior['prior_optimizer_steps']+sum(r['optimizer_steps'] for r in history)
    if observed<17307:raise ValueError('Insufficient independent supervised update history')
    recovery_dir=stage_dir/'completed_recovery';recovery_dir.mkdir(exist_ok=True)
    audit_path=recovery_dir/'artifact_audit.json'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONUNBUFFERED':'1'};env.pop('SMOKE_TEST',None)
    env['PYTHONPATH']=str(pathlib.Path(__file__).resolve().parents[2])+os.pathsep+env.get('PYTHONPATH','')
    command=[config.experiment.sandbox.python_path,str(pathlib.Path(__file__).resolve()),'--audit',str(workspace),str(audit_path)]
    session.log('RECOVERY','Reloading saved final weights and rescoring all saved predictions on CPU; no training')
    with (recovery_dir/'audit.log').open('w') as log:
        subprocess.run(command,env=env,cwd=workspace,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
    proof=read(audit_path)
    if proof.get('verified') is not True:raise ValueError('CPU reconciliation audit did not pass')
    if proof['artifacts']['results.json']!=original['results_sha256']:raise ValueError('Completed results changed')
    recovered={**original,'success':True,'errors':[],
        'verification_mode':'completed_artifact_reconciliation_no_training_or_inference',
        'original_failed_report':str(report_path),'original_failed_report_sha256':file_hash(report_path),
        'original_errors':original['errors'],'artifact_audit':str(audit_path),
        'predictions':proof['predictions'],
        'resumed_completed_run':{'prior_optimizer_steps':observed,'evidence':prior['evidence']+history,
            'formal_unique_updates':17307,'checkpoint_sha256':proof['artifacts']['outputs/model.pt'],
            'note':'Original checkpoint_verified remains false for benchmark-only optimizers. '
                   'CPU reload independently verified all three formal final/resume states and the deliverable alias; '
                   'all original supervised reports remain unchanged.'}}
    new_report=recovery_dir/'execution_report.json';write(new_report,recovered)
    receipt=create_receipt(workspace,run_dir,new_report,config);validate_receipt(receipt,experiment_dir,run_dir,config)
    runs=stage_dir/'runs'
    for name in ['results.json','run_report.json','verified_run_receipt.json','completed_run_scope.md']:
        path=runs/name
        if path.is_file():shutil.copy2(path,recovery_dir/(name+'.before'))
    shutil.copy2(workspace/'results.json',runs/'results.json')
    write(runs/'verified_run_receipt.json',receipt)
    write(runs/'run_report.json',{'success':True,'has_results':True,'results':original['results'],
        'iterations':0,'tool_calls':0,'errors':[],'elapsed_sec':0,'execution':recovered,
        'note':'Reconciled completed artifacts; original supervision failure is preserved separately.'})
    scope=('Completed 3 one-epoch conditions, 5769 formal updates each, with full val 4528 and test 12394 groups '
           'for all 5 model/input conditions. Required fixed diagnostics are complete. '
           'Do not train, tune, or select models from test results. All conditions used one seed. '
           'Baseline parse failures and collapsed outputs must be retained and discussed; '
           'do not interpret invalid-output baseline scores as evidence of superior forensic ability. '
           'Literature archive verification and manuscript preparation remain pending. '
           'The original observer failed because evaluation-only recovery trained benchmark models, '
           'whereas model.pt refers to the previously trained final model. See completed_recovery/artifact_audit.json.')
    (runs/'completed_run_scope.md').write_text(scope,encoding='utf-8')
    # Compact scientific evidence is enough here; the receipt points to immutable original raw outputs.
    target=runs/'completed_artifact_audit.json';shutil.copy2(audit_path,target)
    session.log('RESULT','Completed run reconciled: all formal weights and full predictions verified; continuing without retraining')
    return StageResult(stage=Stage.EXPERIMENT_RUN,status=StageStatus.DONE,artifacts=('runs/','completed_recovery/'),
                       decision='proceed',evidence_refs=('runs/verified_run_receipt.json','completed_recovery/artifact_audit.json'))


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1]!='--audit':raise SystemExit('Expected --audit WORKSPACE DESTINATION')
    audit(sys.argv[2],sys.argv[3])
