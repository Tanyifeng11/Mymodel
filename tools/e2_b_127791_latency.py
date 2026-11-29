"""在同一卡上分段计时 E2 单头、四图统一 12.5%、再加 RMS 门控。"""
import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from tools import e2_b_127791_latency_metrics as quality
from tools import e2_b_fixed_band_continue64 as source
from tools.e2_f68_e1_outwear_independent import BAND_RULE, band_edit, roi
from tools.e2_fft_experiment import environment


single, init, tail = source.single, source.init, source.tail
ft = single.ft
RUN = 'single_gpu_latency_127791_four_image_rms_20261129'


def timed(function, *args, cuda=False):
    if cuda:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    result = function(*args)
    if cuda:
        torch.cuda.synchronize()
    return result, (perf_counter_ns()-start)/1e6


def four_images(args, models, pair, mask, a, start):
    core, pipe, net, original = models[:4]
    off, noise, _ = tail.joint.sample(args, core, pipe, net, pair, tail.CONDITION)
    on, other, _ = tail.joint.sample(args, core, pipe, net, pair, tail.CONDITION, b=original)
    assert noise == other
    state = tail.cache_prefix(args, core, pipe, net, original, pair)
    images = []
    for head in (a, start):
        image = tail.decode(pipe, tail.trajectory(args, models, head, pair, state, mask))
        images.append(ft.rgb8(image))
        net.adapter.clear()
    return np.asarray(off), np.asarray(on), *images


def fuse(images, mask):
    off, on, a, start = images
    donor = tail.mix_pixels(off, on, mask, {'blend':.25})['blend']
    alpha = ft.fused.alpha(mask)
    offline = ft.fused.pixels_mixed(a, donor, alpha)
    current = ft.fused.pixels_mixed(start, donor, alpha)
    return ft.uniform_mix(current, offline, mask)


def apply_rms(image, mask, category):
    core = roi.regions(mask, BAND_RULE['core_radius'])[0]
    return band_edit(image, core, category)


def describe(values):
    values = np.asarray(values, dtype='float64')
    if len(values) == 0:
        return None
    return dict(n=len(values), mean=float(values.mean()), p50=float(np.median(values)),
                p90=float(np.quantile(values,.9)), min=float(values.min()), max=float(values.max()))


@torch.no_grad()
def run(args, spec, refs):
    assert torch.cuda.device_count() == 1
    models = init.load(args)
    head, params = source.restore_control(args, models)
    source.ab.audit_frozen(args, models, head, params)
    head.eval().requires_grad_(False)
    a, _ = init.head_for(args, models, 'A')
    start, trained = init.head_for(args, models, 'f68')
    archived_start = args.source/'f68/step0.pt'
    assert tail.sha(archived_start) == single.fusion.START_SHA
    saved = torch.load(archived_start,map_location='cpu',weights_only=True)
    assert trained.keys() == saved.keys()
    assert all(torch.equal(p.detach().cpu(),saved[key]) for key,p in trained.items())
    for module in (a,start):
        module.eval().requires_grad_(False)

    def single_image(pair):
        return single.full(args,models,pair,head)[2]

    def record(pair, single_first):
        mask = tail.case_mask(args,pair)
        if single_first:
            one, one_ms = timed(single_image,pair,cuda=True)
        images, four_ms = timed(four_images,args,models,pair,mask,a,start,cuda=True)
        combined, fuse_ms = timed(fuse,images,mask)
        (gated, gate), rms_ms = timed(apply_rms,combined,mask,pair['category'])
        if not single_first:
            one, one_ms = timed(single_image,pair,cuda=True)
        case = pair['case_id']
        for arm,pixels in (('single',one),('fusion',combined)):
            np.testing.assert_array_equal(pixels,np.asarray(tail.rgb(refs[case][arm])),
                                          err_msg=f'{case}/{arm} 与归档不符')
        changed = int(np.count_nonzero(np.any(gated!=combined,axis=-1)))
        return gated, dict(case_id=case, category=pair['category'], single_first=single_first,
            single_generate_ms=one_ms, four_generate_ms=four_ms, four_fusion_ms=fuse_ms,
            rms_gate_ms=rms_ms, single_total_ms=one_ms, fusion_total_ms=four_ms+fuse_ms,
            rms_total_ms=four_ms+fuse_ms+rms_ms, edited_pixels=changed, **gate)

    pairs = args.pairs['test64']
    warmup = [next(p for p in pairs if p['category']==category) for category in tail.distill.CATEGORIES]
    for i,pair in enumerate(warmup):
        record(pair, i%2==0)
        print('LATENCY_WARMUP_OK', pair['case_id'], flush=True)
    rows, edits = [], {}
    for i,pair in enumerate(pairs,1):
        gated, row = record(pair,i%2==1)
        rows.append(row)
        if row['edited_pixels']:
            path = args.run/'rms_images'/(row['case_id']+'.png')
            ft.fused.save_png(path,gated)
            edits[row['case_id']] = path
        if i%8 == 0:
            print('LATENCY_MEASURED',i,len(pairs),'edited',len(edits),flush=True)
    fields = ('single_generate_ms','four_generate_ms','four_fusion_ms','rms_gate_ms',
              'single_total_ms','fusion_total_ms','rms_total_ms')
    summary = {key:describe([row[key] for row in rows]) for key in fields}
    summary['gate_edit_ms'] = describe([row['rms_gate_ms'] for row in rows if row['edited_pixels']])
    summary['gate_no_edit_ms'] = describe([row['rms_gate_ms'] for row in rows if not row['edited_pixels']])
    summary['fusion_minus_single_ms'] = describe([row['fusion_total_ms']-row['single_total_ms'] for row in rows])
    summary['fusion_over_single'] = describe([row['fusion_total_ms']/row['single_total_ms'] for row in rows])
    tail.write(args.run/'latency.json',dict(rows=rows, summary=summary, warmup=[p['case_id'] for p in warmup],
        gpu=torch.cuda.get_device_name(), gpu_mapping=os.environ.get('CUDA_VISIBLE_DEVICES'),
        job=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME'),
        torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads(), pairs=len(rows),
        protocol_sha256=tail.sha(spec), exact_archive_pixels=True, optimizer_updates=0))
    assert tail.tensor_set(models[-1]) == args.original['frozen_model_hashes']
    assert init.head_hash(head) == args.control_digest
    return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--check',action='store_true')
    options = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    args, _, contract, _ = source.setup(options.prior,'cpu' if options.check else 'cuda:0')
    frozen = args.run
    args.run = frozen.parent/RUN
    rows,features,refs = quality.load(args,frozen)
    pairs = args.pairs['test64']
    assert len(rows)==len(pairs)==64 and set(refs)=={p['case_id'] for p in pairs}
    if options.check:
        print('LATENCY_PRECHECK',len(pairs),Counter(p['category'] for p in pairs),flush=True)
        return
    args.run.mkdir(parents=True,exist_ok=True)
    (args.run/'rms_images').mkdir(exist_ok=True)
    spec = args.run/'protocol.json'
    tail.write(spec,dict(base_sha256=init.BASE_SHA, B_sha256=contract['control_weights_sha256'],
        A_sha256=init.A_SHA, fusion_start_sha256=single.fusion.START_SHA, f68_sha256=tail.CHECKPOINT_SHA,
        sampler=args.protocol['sampler'], rms=BAND_RULE, batch=1, warmup=4, pairs=[p['case_id'] for p in pairs],
        cpu_mask_load='shared archived sketch mask loaded before timer; model native input setup included in generation',
        generation='synchronized wall time through RGB8 in RAM; no output PNG writes in timed stages',
        fusion='wall time of 0.25 donor, edge/background fusion and uniform 0.125 mix',
        gate='CPU wall time including mask erosion and historical fixed RMS band_edit',
        rms_total='four-route generation and fusion on same image, plus separately measured RMS',
        shared_prefix='A and f68 fourth route share frozen 44-step prefix; off and original f68 run normally',
        optimizer_updates=0, environment=environment()))
    edits = run(args,spec,refs)
    result, rows, features = quality.evaluate(args,rows,features,edits)
    tail.write(args.run/'metrics.json',result)
    tail.write(args.run/'per_pair.json',rows)
    np.savez_compressed(args.run/'pool3.npz',**features)
    init.fid.pack(args.run,['protocol.json','latency.json','metrics.json','per_pair.json','pool3.npz'])
    print('LATENCY_COMPLETE',len(rows),len(edits),tail.sha(args.run/'review.zip'),flush=True)


if __name__ == '__main__':
    main()
