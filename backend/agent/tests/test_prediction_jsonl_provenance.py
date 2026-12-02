import json
from pathlib import Path
from researchclaw.training.predictions import check_predictions


def write_rows(root,rows):
    path=root/'test_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    return path


def traced(index,pred):
    return {'sample_id':str(index),'pred':pred,'raw':json.dumps(pred),
            'cache_namespace':'a'*64,'generation_call_id':f'call-{index}'}


def test_jsonl_records_are_loaded_as_prediction_values(tmp_path):
    write_rows(tmp_path,[{'sample_id':'0','pred':[0,0]},{'sample_id':'1','pred':[0,1]}])
    result=check_predictions(tmp_path)
    assert result['checked']==2 and not result['unreadable'] and not result['degenerate']


def test_cache_envelopes_do_not_count_as_predictions(tmp_path):
    write_rows(tmp_path/'prediction_cache',[{'namespace':'a'*64,'key':'key','response':{'pred':[0]}}])
    result=check_predictions(tmp_path)
    assert result['checked']==0 and result['groups']==[]


def test_unique_ids_do_not_hide_unverified_constant_predictions(tmp_path):
    write_rows(tmp_path,[{'sample_id':'0','pred':[0,0]},{'sample_id':'1','pred':[0,0]}])
    assert check_predictions(tmp_path)['degenerate']


def test_raw_model_constant_outputs_remain_visible_as_negative_results(tmp_path):
    write_rows(tmp_path,[traced(0,[0,0]),traced(1,[0,0])])
    result=check_predictions(tmp_path)
    assert not result['degenerate'] and result['warnings']
    assert result['groups'][0]['degenerate'] and result['groups'][0]['model_output_provenance']['rows']==2


def test_mismatched_raw_values_do_not_bypass_constant_guard(tmp_path):
    rows=[traced(0,[0,0]),traced(1,[0,0])]
    for row in rows:row['raw']='[1, 1]'
    write_rows(tmp_path,rows)
    assert check_predictions(tmp_path)['degenerate']


def test_truncated_jsonl_is_reported_unreadable(tmp_path):
    path=write_rows(tmp_path,[{'sample_id':'0','pred':[0,1]}])
    with path.open('a') as handle:handle.write('{"partial":')
    assert check_predictions(tmp_path)['unreadable']


def test_scattered_single_image_trace_checks_all_calls(tmp_path):
    rows=[]
    for index in range(2):
        row={'sample_id':str(index),'pred':[0,0],'cache_namespace':'a'*64,
             'calls':[traced(index*2,[0]),traced(index*2+1,[0])]}
        rows.append(row)
    write_rows(tmp_path,rows)
    assert check_predictions(tmp_path)['warnings']
    rows[0]['calls'][0]['raw']='[1]';write_rows(tmp_path,rows)
    assert check_predictions(tmp_path)['degenerate']


def test_legacy_json_and_csv_formats_are_still_checked(tmp_path):
    (tmp_path/'test_predictions.json').write_text(json.dumps({'predictions':[0,1]}))
    (tmp_path/'test_predictions.csv').write_text('id,prediction\n0,0\n1,1\n')
    result=check_predictions(tmp_path)
    assert result['checked']==4 and not result['degenerate'] and not result['unreadable']
