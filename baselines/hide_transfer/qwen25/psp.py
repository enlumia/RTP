"""Frozen native-HiDe + PSP follow-up for Qwen2.5-VL on all 606 ZoomBench rows."""
from common import *
import base64, collections, gc, io, re, traceback

OUT = ROOT / 'qwen25_hide_psp'


def pixel_signature(image):
    return hashlib.sha256(str((image.mode, image.size)).encode() + image.tobytes()).hexdigest()


def native_render(get_box, image_path, boxes):
    from PIL import Image
    original_save = Image.Image.save
    def save_without_debug(self, fp, *args, **kwargs):
        if isinstance(fp, (str, Path)) and Path(fp).name.startswith('case_SPAR_'):
            return None
        return original_save(self, fp, *args, **kwargs)
    Image.Image.save = save_without_debug
    try:
        encoded, _ = get_box.compact_and_center_with_relative_pos(0, 1, str(image_path), boxes)
    finally:
        Image.Image.save = original_save
    images = []
    for item in encoded or []:
        payload = base64.b64decode(item.split(',', 1)[1])
        with Image.open(io.BytesIO(payload)) as image:
            images.append(image.copy())
    return images


def visual_tokens(inputs, processor):
    grid = inputs.get('image_grid_thw')
    if grid is None:
        return 0, []
    values = grid.detach().cpu().tolist()
    merge = int(processor.image_processor.merge_size)
    return sum(int(t * h * w // (merge * merge)) for t, h, w in values), values


def main():
    import numpy as np
    import torch
    import transformers
    from PIL import Image

    OUT.mkdir(exist_ok=True)
    protocol_path = ROOT / 'psp_protocol.json'
    protocol = load(protocol_path)
    assert protocol['status'] == 'FROZEN'
    assert sha(ROOT / 'hide_psp_frontend_manifest.json') == protocol['frontend_manifest_sha256']
    assert sha(ROOT / 'manifest606.json') == protocol['manifest606_sha256']
    for source, expected in protocol['source_sha256'].items():
        assert sha(source) == expected, source
    guard()

    rows = load(ROOT / 'manifest606.json')['rows']
    front_rows = load(ROOT / 'hide_psp_frontend_manifest.json')
    hide_rows = read(ROOT / 'qwen25_hide/results.jsonl')
    assert len(rows) == len(front_rows) == len(hide_rows) == 606
    front = {item['id']: item for item in front_rows}
    hide = {item['id']: item for item in hide_rows}
    assert set(front) == set(hide) == {row['id'] for row in rows}
    assert all(item['status'] == 'ok' for item in hide.values())

    sys.path.insert(0, str(REL / 'baselines/hide/qwen25'))
    import Get_box as native_get_box
    # Keep a direct reference to the released HiDe functions for its renderer
    # and final decoder, then let the RTP adapter import its own same-named
    # Get_box module (which includes helper APIs absent from HiDe's copy).
    sys.modules.pop('Get_box', None)
    m = module('zoom_submitted_qwen25_hide_psp', REL / 'rtp/adapters/qwen25/rtp_runner.py')
    sys.path.insert(0, str(REL / 'rtp/psp'))
    from psp_selector import (
        select_posterior_sufficient_pruning,
        option_null_observation_prompt,
        presence_observation_prompt,
    )

    torch.manual_seed(39328)
    np.random.seed(39328)
    model, processor = m.load_model(CONFIG['model'], CONFIG['max_pixels'])
    adapter = m.Qwen25Adapter(model, processor, generate_use_cache=True)
    model.eval()
    OUT.mkdir(exist_ok=True)
    dump(OUT / protocol['environment_record'], dict(
        time_utc=now(), python=sys.version, torch=torch.__version__,
        transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
        model_path=CONFIG['model'], config=CONFIG,
        protocol_sha256=sha(protocol_path),
        base_answer_calls=0,
        final_answer_decoder='released HiDe Qwen2.5 Get_box.messages2out; greedy max_new_tokens=1024',
        frontend_eligible=sum(bool(x['eligible']) for x in front_rows),
        frontend_abstained=sum(not bool(x['eligible']) for x in front_rows),
    ))

    out_rows = read(OUT / 'results.jsonl')
    successful = {r['id'] for r in out_rows if r.get('status') == 'ok'}
    assert len(successful) == len([r for r in out_rows if r.get('status') == 'ok']), 'duplicate successful output IDs'
    cached_observations = {}
    for row in read(OUT / 'observation_rows.jsonl'):
        key = (row['id'], int(row['observation']['entry_idx']))
        cached_observations[key] = row['observation']
    prob_cache = {}
    for observation in cached_observations.values():
        prob_cache[observation['cache_key']] = observation['probabilities']

    progress('hide_psp', state='running', substage='model_loaded', completed=len(successful), expected=606)
    for index, row in enumerate(rows, 1):
        sid = row['id']
        if sid in successful:
            continue
        guard()
        assert sha(row['image']) == row['image_sha256']
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        base = hide[sid]
        descriptor = front[sid]
        entries = descriptor.get('entries', [])
        roles = descriptor.get('roles', [])
        result = dict(
            id=sid, gt=row['gt'], image_sha256=row['image_sha256'],
            image_rgb_sha256=row['image_rgb_sha256'],
            baseline_hide_answer=base['answer'], baseline_hide_raw=base.get('raw', ''),
            baseline_hide_visual_tokens=base.get('final_input_measurements', {}).get('visual_tokens'),
            frontend_eligible=bool(descriptor.get('eligible')),
            frontend_reason=descriptor.get('reason'), roles=roles,
            candidate_count=len(entries), base_answer_calls=0,
        )
        progress('hide_psp', state='running', substage='sample_start', completed=len(successful), expected=606, current_id=sid, current_index=index, eligible=result['frontend_eligible'], candidates=len(entries))
        gpu_forwards = 0
        reuse_count = 0
        try:
            if not descriptor.get('eligible'):
                result.update(
                    status='ok', psp_status='abstained_frontend',
                    abstention_reason=descriptor.get('reason'), answer=base['answer'], raw=base.get('raw', ''),
                    answer_source='native_HiDe_preserved_frontend_abstention',
                    selected_indices=list(range(len(entries))),
                    crop_signature=[{k: p[k] for k in ('mode', 'size', 'sha256')} for p in base.get('render_payload', [])],
                    visual_tokens=result['baseline_hide_visual_tokens'], observations=[],
                    diagnostics=dict(abstained=True, reason=descriptor.get('reason')),
                )
            elif all(count == 1 for count in descriptor['role_counts']):
                selected = list(range(len(entries)))
                result.update(status='ok', psp_status='singleton_shortcut', selected_indices=selected, observations=[], diagnostics=dict(abstained=True, reason='one_candidate_per_role'))
                all_images = native_render(native_get_box, row['image'], [entry['box'] for entry in entries])
                signature = [dict(mode=im.mode, size=list(im.size), sha256=pixel_signature(im)) for im in all_images]
                expected = [{k: p[k] for k in ('mode', 'size', 'sha256')} for p in base.get('render_payload', [])]
                assert signature == expected, 'final native crop differs from saved HiDe crop'
                result.update(crop_signature=signature, selected_component_count=len(selected))
                if signature == expected:
                    result.update(answer=base['answer'], raw=base.get('raw', ''), answer_source='identical_HiDe_render_reuse', visual_tokens=result['baseline_hide_visual_tokens'])
                else:
                    raise RuntimeError('singleton selected input parity mismatch')
            else:
                family = 'option_null' if len(roles) == 1 else 'presence'
                symbols = ['A', 'B', 'C', 'D', 'X'] if family == 'option_null' else ['Y', 'N']
                observations = []
                per_sample_cache = {}
                for entry in entries:
                    j = int(entry['entry_idx'])
                    role = int(entry['entity_pos'])
                    entity = roles[role]
                    prompt = option_null_observation_prompt(entity, row['Text'], symbols) if family == 'option_null' else presence_observation_prompt(entity)
                    crop_images = native_render(native_get_box, row['image'], [entry['box']])
                    if len(crop_images) != 1:
                        raise RuntimeError(f'candidate renderer returned {len(crop_images)} crops for entry {j}')
                    crop = crop_images[0]
                    crop_sig = dict(mode=crop.mode, size=list(crop.size), sha256=pixel_signature(crop))
                    cache_key = digest(json.dumps([crop_sig, prompt, symbols], ensure_ascii=False, sort_keys=True).encode())
                    old = cached_observations.get((sid, j))
                    if old is not None:
                        assert old['cache_key'] == cache_key and old['box'] == entry['box'] and int(old['entity_pos']) == role
                        probabilities = old['probabilities']
                        provenance = old.get('source', 'resumed_observation_cache')
                        reuse_count += 1
                    elif cache_key in per_sample_cache:
                        probabilities = per_sample_cache[cache_key]
                        provenance = 'identical_crop_prompt_reuse'
                        reuse_count += 1
                    elif cache_key in prob_cache:
                        probabilities = prob_cache[cache_key]
                        provenance = 'identical_crop_prompt_reuse_from_previous_sample'
                        reuse_count += 1
                    else:
                        probabilities = adapter.score_symbols([crop], prompt, symbols, CONFIG)
                        gpu_forwards += 1
                        provenance = 'fresh_symbol_forward'
                    valid_probability = 1.0 - float(probabilities['X']) if family == 'option_null' else float(probabilities['Y'])
                    observation = {
                        **entry, 'observation_prompt': prompt, 'observation_symbols': symbols,
                        'probabilities': probabilities, 'valid_probability': valid_probability,
                        'evidence_bayes_factor': valid_probability / max(1.0 - valid_probability, 1e-12),
                        'crop_signature': crop_sig, 'cache_key': cache_key, 'source': provenance,
                    }
                    if old is None:
                        append(OUT / 'observation_rows.jsonl', dict(id=sid, observation=observation))
                        cached_observations[(sid, j)] = observation
                    per_sample_cache[cache_key] = probabilities
                    prob_cache[cache_key] = probabilities
                    observations.append(observation)
                    progress('hide_psp', state='running', substage='PSP_observation', completed=len(successful), expected=606, current_id=sid, candidate=j + 1, candidates=len(entries), gpu_forwards=gpu_forwards)

                selected, diagnostics = select_posterior_sufficient_pruning(len(roles), range(len(entries)), observations)
                selected_set = set(selected)
                chosen_boxes = [entry['box'] for entry in entries if int(entry['entry_idx']) in selected_set]
                final_images = native_render(native_get_box, row['image'], chosen_boxes)
                signature = [dict(mode=im.mode, size=list(im.size), sha256=pixel_signature(im)) for im in final_images]
                expected = [{k: p[k] for k in ('mode', 'size', 'sha256')} for p in base.get('render_payload', [])]
                if not final_images:
                    raise RuntimeError('PSP-selected native renderer returned no image')
                if signature == expected:
                    answer, raw = base['answer'], base.get('raw', '')
                    answer_source = 'identical_HiDe_render_reuse'
                    visual = result['baseline_hide_visual_tokens']
                else:
                    messages = m.messages([row['image']] + final_images, base['final_prompt'])
                    _, _, _, inputs, _ = native_get_box.get_inputs(messages, processor, model)
                    visual, grid = visual_tokens(inputs, processor)
                    output, _ = native_get_box.messages2out(model, processor, inputs)
                    raw = str(output[0] if output else '')
                    answer = m.answer_letter(raw)
                    answer_source = 'fresh_native_HiDe_decoder'
                    result['image_grid_thw'] = grid
                result.update(
                    status='ok', psp_status='applied', observation_family=family,
                    answer=answer, raw=raw, answer_source=answer_source,
                    selected_indices=selected, selected_component_count=len(selected),
                    selected_boxes=chosen_boxes, crop_signature=signature,
                    visual_tokens=visual, diagnostics=diagnostics, observations=observations,
                )
        except Exception as error:
            append(OUT / 'failures.jsonl', dict(id=sid, error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(), gpu_observation_forwards=gpu_forwards, time_utc=now()))
            torch.cuda.empty_cache()
            result.update(
                status='ok', psp_status='abstained_runtime_error',
                abstention_reason=f'{type(error).__name__}: {error}',
                answer=base['answer'], raw=base.get('raw', ''),
                answer_source='native_HiDe_preserved_runtime_abstention',
                selected_indices=list(range(len(entries))), selected_component_count=len(entries),
                crop_signature=[{k: p[k] for k in ('mode', 'size', 'sha256')} for p in base.get('render_payload', [])],
                visual_tokens=result['baseline_hide_visual_tokens'], observations=[],
                diagnostics=dict(abstained=True, runtime_error=type(error).__name__),
            )
        result.update(gpu_observation_forwards=gpu_forwards, observation_reuse_count=reuse_count, elapsed_seconds=time.perf_counter() - started, peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2)
        append(OUT / 'results.jsonl', result)
        successful.add(sid)
        append(OUT / 'heartbeat.jsonl', dict(time_utc=now(), completed=len(successful), expected=606, id=sid, psp_status=result.get('psp_status'), candidates=len(entries), selected=result.get('selected_component_count'), observation_forwards=gpu_forwards))
        progress('hide_psp', state='running', substage='sample_saved', completed=len(successful), expected=606, current_id=sid, psp_status=result.get('psp_status'), gpu_observation_forwards=gpu_forwards, last_seconds=round(time.perf_counter() - started, 3))
        print(json.dumps(dict(completed=len(successful), expected=606, id=sid, psp_status=result.get('psp_status'), candidates=len(entries), selected=result.get('selected_component_count'), gpu_observation_forwards=gpu_forwards, seconds=round(time.perf_counter() - started, 2)), ensure_ascii=False), flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    assert len(successful) == 606, f'Expected 606 unique successful paired rows, got {len(successful)}'
    progress('hide_psp', state='complete', substage='gpu_complete', completed=606, expected=606)
    print('HIDE_PSP_ZOOMBENCH_ALL606_COMPLETE', flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        OUT.mkdir(exist_ok=True)
        append(OUT / 'fatal.jsonl', dict(time_utc=now(), error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
        raise
