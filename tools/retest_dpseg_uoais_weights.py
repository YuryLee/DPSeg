#!/usr/bin/env python3
"""Retest compatible current inference improvements with prior UOAIS weights.

The original Swin-Tiny/XYZ backbone and trained352-channel point heads remain
unchanged. New inference selection is applied without loading course weights.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.predict_dpseg import check_manifest, digest, read, resolve, write

COUNTS = {'osd': 111, 'ocid': 2390}


def now():
    return datetime.now(timezone.utc).isoformat()


def assert_sources(protocol):
    for name, checksum in protocol['source_sha256'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f'Retest source changed: {name}')


def prepare(output, gpus):
    if output.exists() or len(gpus) != 2 or len(set(gpus)) != 2:
        raise ValueError('Use a new output directory and two distinct GPU IDs')
    benchmark = ROOT/'reports/dafusion_benchmark_comparison'
    base_run = benchmark/'uoais_dpseg_swint_20ep'
    point_run = benchmark/'uoais_dpseg_point_5ep'
    selection = read(benchmark/'uoais_dpseg_system_val_full_v1/selection.json')
    weights = {'base': dict(path=str(base_run/'best.pt'), sha256=selection['base_checkpoint_sha256']),
               'heads': dict(path=str(point_run/'best_point_depth.pt'), sha256=selection['point_checkpoint_sha256'])}
    for item in weights.values():
        if digest(item['path']) != item['sha256']:
            raise ValueError('Prior selected UOAIS checkpoint changed')
    base_state, point_state = read(base_run/'run.json'), read(point_run/'run.json')
    if (base_state['status'] != 'training_completed' or base_state['state']['epoch'] != 20
            or point_state['status'] != 'training_completed' or point_state['state']['epoch'] != 5):
        raise ValueError('Original full UOAIS training budget not completed')
    from tools.train_uoais_point import point_sources
    if point_sources() != point_state['source_sha256']:
        raise ValueError('Original UOAIS point sources changed')
    from rgbd_seg.uois_benchmark_data import BenchmarkDataset
    from rgbd_seg.uois_benchmark_metrics import reference_provenance
    sources = copy.deepcopy(point_state['source_sha256'])
    sources.update({name: digest(ROOT / name) for name in (
        'tools/retest_dpseg_uoais_weights.py', 'tools/score_uois_benchmark.py',
        'rgbd_seg/uois_benchmark_data.py', 'rgbd_seg/uois_benchmark_geometry.py',
        'rgbd_seg/uois_benchmark_metrics.py','rgbd_seg/course_dpseg.py',
        'rgbd_seg/course_guarded_merge.py','rgbd_seg/course_swinl_removal.py',
        'rgbd_seg/course_depth_backbone_points.py','rgbd_seg/course_depth_backbone_system.py')})
    datasets = {}
    for split, count in COUNTS.items():
        path = ROOT / f'data/uois/{split}_manifest.json'
        data = BenchmarkDataset(path)
        if len(data) != count or data.manifest['dataset'] != split:
            raise ValueError('Wrong/incomplete original test set')
        datasets[split] = dict(manifest=str(path), manifest_sha256=digest(path),
            images=count, ids=[r['id'] for r in data.records],
            original_RGB_depth_GT_hashes_verified=True,
            original_empty_GT_images=sum(not r['objects'] for r in data.records))
    old = ROOT / 'reports/dafusion_benchmark_comparison/uoais_system_available_benchmarks_v1.json'
    old_check = read(old.with_name('uoais_system_available_benchmarks_v1_check.json'))
    if old_check['status'] != 'passed' or digest(old) != old_check['artifact_sha256'][str(old)]:
        raise ValueError('Historical verified comparison changed')
    from rgbd_seg.course_guarded_merge import POLICY as MERGE_POLICY
    protocol = dict(schema='dpseg-uoais-weights-current-inference-v1', created_utc=now(),
        gpus=gpus, datasets=datasets, base_run=str(base_run), point_run=str(point_run),
        weights=weights, source_sha256=sources, original_validation_selection=selection,
        model=dict(backbone='Swin-Tiny', depth_encoding='xyz', base_selected_epoch=17,
                   point_selected_epoch=4, fine_channels=352), merge_policy=MERGE_POLICY,
        model_training_dataset='UOAIS-Sim official45000 train/5000 val, identical selected checkpoints to previous test',
        model_input_keys=['image', 'depth_m', 'depth_valid','camera_K'], model_uses_camera_intrinsics=True,
        inference='Old trained backbone/head with current global_guard_edge_consensus selection; whole image plus four640 crops',
        geometry='Same historical centered1024 letterbox, RGB bilinear, depth/valid nearest-exact; native RLE restoration',
        scoring=dict(threshold=.5, comparison='strictly greater',
            overlap='ascending confidence; highest score wins', resolution='original native GT',
            aggregation='per-image arithmetic mean including all empty GT', reference=reference_provenance()),
        old_reference=dict(path=str(old), sha256=digest(old)),
        test_used_for_tuning=False, expected_timeout_hours=24,
        scope='Same UOAIS trained weights; compare compatible inference changes only. New Swin-L/no-K architecture is not evaluated.')
    output.mkdir(parents=True)
    write(output / 'protocol.json', protocol)
    write(output / 'original_validation_selection.json', selection)
    write(output / 'preflight.json', dict(status='passed', created_utc=now(),
        weights_verified=True, UOAIS_training_budgets_verified=True,
        datasets=datasets, source_files=len(sources)))
    print(json.dumps(dict(status='prepared', output=str(output), images=sum(COUNTS.values()))), flush=True)


def load_model(output):
    protocol = read(output / 'protocol.json')
    assert_sources(protocol)
    import torch
    from rgbd_seg.uoais_point_training import load_uoais_base
    from rgbd_seg.course_point_refinement import PairedPointHeads
    from tools.train_uoais_point import point_sources
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.manual_seed(17); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    adapter, _, base = load_uoais_base(protocol['base_run'], device=torch.device('cuda:0'))
    if base['checkpoint_sha256'] != protocol['weights']['base']['sha256']:
        raise ValueError('Wrong UOAIS base loaded')
    path = protocol['weights']['heads']['path']
    if digest(path) != protocol['weights']['heads']['sha256']:
        raise ValueError('UOAIS head identity changed')
    saved = torch.load(path,map_location='cpu',weights_only=False)
    if (saved['base_checkpoint_sha256'] != base['checkpoint_sha256']
            or saved['source_sha256'] != point_sources()
            or saved['selection']['images'] != 5000):
        raise ValueError('Head does not belong to selected UOAIS base')
    heads = PairedPointHeads()
    heads.load_state_dict(saved['heads'],strict=True)
    heads.eval().requires_grad_(False).to(adapter.device)
    return protocol, adapter, heads


def current_inference(adapter, heads, sample, *, verify_legacy=False):
    from rgbd_seg.course_point_refinement import frozen_features
    from rgbd_seg.course_tiled_probability import candidates_from_logits, refined_public, merge_candidates
    from rgbd_seg.course_depth_backbone_system import crop_sample
    from rgbd_seg.course_swinl_removal import refine_candidates
    from rgbd_seg.course_guarded_merge import select_candidates
    from rgbd_seg.course_dpseg import four_tile_geometry
    if set(sample) != {'image','depth_m','depth_valid','camera_K'}:
        raise ValueError('UOAIS trained XYZ model requires RGB/depth/valid/K only')
    candidates, cache = [], {}
    geometry = four_tile_geometry(.4)
    for view_id,bounds in enumerate(geometry['bounds']):
        view = sample if view_id==0 else crop_sample(sample,bounds)
        outputs,fine,sizes,_,_ = frozen_features(adapter,[view])
        if sizes['padded_size'] != (1024,1024) or fine.shape[1] != 352:
            raise ValueError('Old checkpoint feature/input geometry mismatch')
        candidates.extend(candidates_from_logits(outputs.class_queries_logits[0],outputs.masks_queries_logits[0],
            padded_size=sizes['padded_size'],image_size=sizes['resized_sizes'][0],
            original_size=sizes['original_sizes'][0],bounds=bounds,full_size=(1024,1024),view_id=view_id))
        cache[view_id]=(fine,outputs.masks_queries_logits[0],view)
    selected,merging=select_candidates(candidates,'global_guard_edge_consensus')
    point=refine_candidates(adapter,heads.depth,selected,cache,(1024,1024))
    values,_=refined_public(point,sample,'probability',adapter.device)
    if [(p['category_id'],p['score']) for p in values] != [(1,c.score) for c in selected]:
        raise ValueError('Inference changes altered selected scores/categories')
    if verify_legacy:
        from rgbd_seg.course_progressive_ablation import tiled_pair
        from tools.check_course_prediction_reload import compare_predictions
        legacy=merge_candidates(candidates)[0]
        reused,_=refined_public(refine_candidates(adapter,heads.depth,legacy,cache,(1024,1024)),
                               sample,'probability',adapter.device)
        _,original,_=tiled_pair(adapter,heads.depth,sample)
        compare_predictions(original,reused,score_tolerance=0.)
    return values,dict(actual_model_input_size_verified=True,model_views=5,merging=merging,
                       original_legacy_path_exactly_checked=verify_legacy)


def predict(adapter, heads, data, index, *, verify_legacy=False):
    from rgbd_seg.uois_benchmark_geometry import letterbox_sample, restore_predictions
    sample, geometry = letterbox_sample(data.inference_sample(index))
    values, stats = current_inference(adapter, heads, sample, verify_legacy=verify_legacy)
    if len(values) > 100 or not stats['actual_model_input_size_verified']:
        raise ValueError('Wrong instance cap or current model input geometry')
    restored = restore_predictions(values, geometry)
    if any(p['segmentation']['size'] != [data.records[index]['height'],
                                         data.records[index]['width']] for p in restored):
        raise ValueError('Native prediction shape differs')
    restored = sorted(restored, key=lambda p: p['score'])
    return dict(image_id=data.records[index]['id'], predictions=restored), dict(
        image_id=data.records[index]['id'], original_size=geometry['original_size'],
        input_size=geometry['input_size'], model_input_keys=list(sample),
        predictions_before_restore=len(values), predictions_after_restore=len(restored),
        actual_model_input_size_verified=True, model_views=stats['model_views'],
        original_legacy_path_exactly_checked=stats['original_legacy_path_exactly_checked'])


def smoke(output):
    import torch
    from rgbd_seg.uois_benchmark_data import BenchmarkDataset
    protocol, adapter, heads = load_model(output)
    checks = []
    with (output / 'smoke_predictions.jsonl').open('x') as stream, torch.inference_mode():
        for split in COUNTS:
            data = BenchmarkDataset(protocol['datasets'][split]['manifest'], verify_hashes=False)
            row, audit = predict(adapter, heads, data, 0, verify_legacy=True)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            checks.append(audit)
            print(json.dumps(dict(status='smoke_sample_passed', dataset=split, **audit)), flush=True)
    write(output / 'smoke.json', dict(status='passed', completed_utc=now(), checks=checks,
        protocol_sha256=digest(output/'protocol.json'), model_inputs_exclude_GT=True,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3))


def worker(output, rank):
    import torch
    from rgbd_seg.uois_benchmark_data import BenchmarkDataset
    protocol = read(output/'protocol.json')
    gate = read(output/'smoke.json')
    if gate['status'] != 'passed' or gate['protocol_sha256'] != digest(output/'protocol.json'):
        raise ValueError('Real-input smoke gate not passed for this protocol')
    protocol, adapter, heads = load_model(output)
    for split in COUNTS:
        specification = protocol['datasets'][split]
        if digest(specification['manifest']) != specification['manifest_sha256']:
            raise ValueError('Original manifest changed')
        data = BenchmarkDataset(specification['manifest'])
        indices = list(range(rank, len(data), 2))
        folder = output / split
        began = time.monotonic()
        total = 0
        with (folder / f'predictions_rank{rank}.jsonl').open('x') as stream, \
                (folder / f'audit_rank{rank}.jsonl').open('x') as audit_stream, torch.inference_mode():
            for position, index in enumerate(indices, 1):
                row, audit = predict(adapter, heads, data, index)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                audit_stream.write(json.dumps(audit, allow_nan=False)+'\n')
                total += len(row['predictions'])
                if position == 1 or position % 10 == 0 or position == len(indices):
                    stream.flush(); audit_stream.flush()
                    progress = dict(status='predicting', split=split, rank=rank,
                        done=position, total=len(indices), updated_utc=now(),
                        elapsed_seconds=time.monotonic()-began)
                    write(folder / f'progress_rank{rank}.json', progress)
                    print(json.dumps(progress), flush=True)
        assert_sources(protocol)
        write(folder / f'completion_rank{rank}.json', dict(status='completed', rank=rank,
            images=len(indices), image_ids=[data.records[i]['id'] for i in indices],
            predictions=total, gpu=torch.cuda.get_device_name(0),
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
            prediction_sha256=digest(folder/f'predictions_rank{rank}.jsonl'),
            audit_sha256=digest(folder/f'audit_rank{rank}.jsonl'),
            elapsed_seconds=time.monotonic()-began, completed_utc=now()))


def collect(output, split):
    protocol = read(output/'protocol.json'); folder = output/split
    expected = protocol['datasets'][split]['ids']; rows = {}
    for rank in (0, 1):
        receipt = read(folder/f'completion_rank{rank}.json')
        path = folder/f'predictions_rank{rank}.jsonl'
        if receipt['status'] != 'completed' or digest(path) != receipt['prediction_sha256']:
            raise ValueError('Incomplete/changed inference shard')
        actual_ids = []
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['image_id'] in rows:
                    raise ValueError('Duplicate image prediction')
                rows[row['image_id']] = row
                actual_ids.append(row['image_id'])
        if actual_ids != expected[rank::2] or actual_ids != receipt['image_ids']:
            raise ValueError('Wrong shard image coverage/order')
    if set(rows) != set(expected):
        raise ValueError('Missing or extra images')
    with (folder/'predictions.jsonl').open('x') as stream:
        for key in expected:
            stream.write(json.dumps(rows[key], allow_nan=False)+'\n')
    write(folder/'completion.json', dict(status='completed', images=len(rows),
        predictions_sha256=digest(folder/'predictions.jsonl'), completed_utc=now(),
        exact_original_image_ids=True, no_GT_supplied_to_model=True))


def report(output):
    protocol = read(output/'protocol.json'); assert_sources(protocol)
    old_path = Path(protocol['old_reference']['path'])
    if digest(old_path) != protocol['old_reference']['sha256']:
        raise ValueError('Historical comparison changed')
    old = read(old_path); rows = []
    from rgbd_seg.uois_benchmark_metrics import PAPER_METRIC_NAMES
    for split in COUNTS:
        evaluation = read(output/split/'scores/evaluation.json')
        if evaluation['status'] != 'completed' or evaluation['images'] != COUNTS[split]:
            raise ValueError('Incomplete score file')
        for stage in ('dafusion', 'depth_point'):
            previous = next(v for v in old['rows'] if v['dataset'] == split and v['stage'] == stage)
            rows.append(dict(dataset=split, method='previous_'+stage,
                training='UOAIS-Sim', **{k: previous[k] for k in PAPER_METRIC_NAMES}))
        rows.append(dict(dataset=split, method='uoais_fixed_weights_new_inference', training='UOAIS-Sim',
                    **{k: evaluation['summary']['metrics'][k] for k in PAPER_METRIC_NAMES}))
    write(output/'comparison.json', dict(status='completed', rows=rows,
        scope=protocol['scope'], protocol_sha256=digest(output/'protocol.json'),
        metrics='Original UOIS seven metrics,0–1; not COCO AP or course APs',
        training_domain_matched=True, same_backbone_and_point_weights=True,
        module_causal_comparison='Combined compatible inference changes; not individual module isolation', test_used_for_tuning=False))
    with (output/'comparison.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['dataset','method','training',*PAPER_METRIC_NAMES])
        writer.writeheader(); writer.writerows(rows)
    lines = ['# 当前 DPSeg 的 OSD／OCID 重测', '', '## Material Passport', '',
        '- Origin Skill: academic-research-suite / experiment-agent',
        '- Origin Mode: run', '- Verification Status: ANALYZED',
        '- Version Label: dpseg_uoais_weights_retest_20261109_v1', '',
        '本轮严格使用上一轮 UOAIS-Sim 基础第17轮和深度点头第4轮权重，骨干为Swin-Tiny，深度编码为原XYZ输入。只应用兼容的新版640切片、global_guard_edge_consensus合并、源视图点细化及概率图深度细化。新版Swin-Large或无内参深度分支没有对应UOAIS训练权重，不在本轮测试范围。测试结果不用于调参。', '',
        '| 数据集 | 系统 | 训练数据 | Overlap F | Boundary F | %75 |',
        '|---|---|---|---:|---:|---:|']
    for row in rows:
        fields = [row['dataset'],row['method'],row['training']]
        fields += ['undefined' if row[k] is None else f'{row[k]*100:.4f}'
                   for k in ('Objects F-measure','Boundary F-measure','obj_detected_075_percentage')]
        lines.append('| '+' | '.join(fields)+' |')
    lines += ['', '表格单位为百分数，CSV／JSON 为0–1。原始 OSD111／OCID2390 全部保留，GT 不缩放，OCID 空场景保留。置信度严格大于0.5、重叠处高置信度优先、%75 为匹配 F 严格大于0.75。原生尺寸预测保存后由独立 CPU 评分进程重新读取并评分。', '',
              '骨干及点头权重均与上轮一致；原有XYZ输入及相机内参保持，不能换成没有对应权重的无内参网络。多个推理步骤共同变化，不能分离单个模块收益。本轮也不替代仍缺原始标注的 OCBD 比较。', '']
    (output/'RESULTS.md').write_text('\n'.join(lines))


def driver(output):
    protocol = read(output/'protocol.json')
    state = dict(status='smoke', started_utc=now(), pid=os.getpid(), completed_splits=[])
    write(output/'state.json', state)
    command = [sys.executable, str(Path(__file__).resolve()), '--output', str(output)]
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = str(protocol['gpus'][0])
    with (output/'smoke.log').open('x') as log:
        subprocess.run([*command,'--mode','smoke'], env=env, cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    children, handles, scorers = [], [], {}
    for split in COUNTS:
        (output/split).mkdir()
    for rank, gpu in enumerate(protocol['gpus']):
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        log = (output/f'worker{rank}.log').open('x'); handles.append(log)
        children.append(subprocess.Popen([*command,'--mode','worker','--rank',str(rank)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    state.update(status='predicting', children=[p.pid for p in children]); write(output/'state.json',state)
    began = time.monotonic()
    while True:
        for split in COUNTS:
            if split not in scorers and all((output/split/f'completion_rank{r}.json').exists() for r in (0,1)):
                collect(output, split)
                log = (output/f'score_{split}.log').open('x'); handles.append(log)
                scorers[split] = subprocess.Popen([sys.executable,str(ROOT/'tools/score_uois_benchmark.py'),
                    '--manifest',protocol['datasets'][split]['manifest'],
                    '--predictions',str(output/split/'predictions.jsonl'),
                    '--output',str(output/split/'scores'), '--score-threshold','0.5',
                    '--model-description','Same prior UOAIS-Sim Swin-T/XYZ base17 and depth-head4; current guarded640 inference; unchanged trained weights'],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        codes = [p.poll() for p in children]
        state.update(updated_utc=now(), child_exit_codes=codes,
            scorer_exit_codes={k:p.poll() for k,p in scorers.items()},
            expected_timeout_exceeded=(time.monotonic()-began)>24*3600)
        write(output/'state.json',state)
        print(json.dumps(state), flush=True)
        if all(code is not None for code in codes):
            if any(code != 0 for code in codes):
                raise RuntimeError('Inference worker failed; no automatic scientific restart')
            break
        time.sleep(30)
    for split,p in scorers.items():
        if p.wait() != 0:
            raise RuntimeError(f'{split} scoring failed')
    if set(scorers) != set(COUNTS):
        raise RuntimeError('Missing full test scoring')
    for handle in handles:
        handle.close()
    report(output)
    state.update(status='completed',completed_splits=list(COUNTS),completed_utc=now())
    write(output/'state.json',state)
    print(json.dumps(state),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['prepare','run','smoke','worker'], required=True)
    parser.add_argument('--gpus', type=int, nargs=2, default=[0,2])
    parser.add_argument('--rank', type=int, choices=[0,1])
    args = parser.parse_args(); output = args.output.resolve()
    try:
        if args.mode == 'prepare': prepare(output,args.gpus)
        elif args.mode == 'run': driver(output)
        elif args.mode == 'smoke': smoke(output)
        else:
            if args.rank is None: parser.error('worker requires --rank')
            worker(output,args.rank)
    except Exception:
        if output.is_dir():
            write(output/f'failure_{args.mode}_{args.rank}.json',dict(status='failed',utc=now(),
                traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
