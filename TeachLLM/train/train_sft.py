#!/usr/bin/env python3
"""Train one role adapter from structured messages. No API and no generated rationale."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data'))
from sft_records import ROLES, encode_record, read_entry, scan_role, select_entries


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, action='append', required=True, help='Role dataset root or mix_manifest.json; repeat for multiple sources')
    p.add_argument('--role', choices=ROLES, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='Qwen/Qwen3-4B-Instruct-2507')
    p.add_argument('--revision', default='main')
    p.add_argument('--method', choices=['qlora', 'lora'], default='qlora')
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--max-train', type=int, default=30000, help='0 uses all retained train records')
    p.add_argument('--max-validation', type=int, default=2000, help='0 uses all validation records')
    p.add_argument('--balance-tasks', action='store_true', help='Stratify the capped train subset by task, without duplicating examples')
    p.add_argument('--preserve-selected-order', action='store_true', help='Use every preselected train and validation record in file order; require explicit matching limits')
    p.add_argument('--keep-ineffective', action='store_true')
    p.add_argument('--sequence-context-turns', type=int, default=0, choices=[0, 1, 2], help='Use a prepared mappo_sequence_v1 dataset with this many past turns')
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--max-steps', type=int, default=-1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--alpha', type=int, default=32)
    p.add_argument('--dropout', type=float, default=.05)
    p.add_argument('--history-dropout', type=float, default=0.0,
                   help='Deterministically hide history for this fraction of train examples (0 preserves baseline)')
    p.add_argument('--save-steps', type=int, default=250)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='auto')
    p.add_argument('--resume', type=Path, help='Explicit Trainer checkpoint directory (includes optimizer state)')
    p.add_argument('--dry-run', action='store_true', help='Validate splits and every selected tokenized example; do not load model weights')
    p.add_argument('--report-to', choices=['none', 'comet_ml'], default='none', help='Optional Comet logging; configure credentials via environment')
    return p.parse_args()


class RecordsDataset:
    def __init__(self, entries, tokenizer, max_length, history_dropout=0.0, seed=42):
        self.entries, self.tokenizer, self.max_length = entries, tokenizer, max_length
        self.history_dropout, self.seed = history_dropout, seed
    def __len__(self): return len(self.entries)
    def __getitem__(self, index):
        encoded, _ = self.encode_with_info(index)
        return encoded

    def encode_with_info(self, index):
        entry = self.entries[index]
        row = read_entry(entry)
        cleared = clear_selected_history(row, entry.source, self.seed, self.history_dropout)
        return encode_record(self.tokenizer, row, self.max_length), cleared


def clear_selected_history(row, source, seed, probability):
    """Apply a stable per-record mask; preserve target, observations and on-disk input."""
    if probability <= 0: return False
    import hashlib
    meta = row['metadata']
    key = json.dumps([seed, source, meta['trajectory_id'], meta['step_id'], meta['agent_id']], separators=(',', ':'))
    draw = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'big') / 2**64
    if draw >= probability: return False
    view = json.loads(row['messages'][1]['content'])
    if not view['selected_action_history']: return False
    view['selected_action_history'] = []
    row['messages'][1]['content'] = json.dumps(view, ensure_ascii=False, separators=(',', ':'))
    return True


class AssistantCollator:
    def __init__(self, pad_id): self.pad_id = pad_id
    def __call__(self, examples):
        import torch
        size = max(len(x['input_ids']) for x in examples)
        result = {k: [] for k in ('input_ids', 'attention_mask', 'labels')}
        for x in examples:
            pad = size-len(x['input_ids'])
            result['input_ids'].append(x['input_ids']+[self.pad_id]*pad)
            result['attention_mask'].append(x['attention_mask']+[0]*pad)
            result['labels'].append(x['labels']+[-100]*pad)
        return {k: torch.tensor(v, dtype=torch.long) for k,v in result.items()}


def main():
    args = arguments()
    import os
    if args.report_to == 'comet_ml' and not args.dry_run:
        if not os.environ.get('COMET_API_KEY'):
            raise ValueError('COMET_API_KEY must be set when --report-to comet_ml')
        try:
            import comet_ml  # noqa: F401; initialize before importing transformers
        except ImportError as exc:
            raise RuntimeError('Install comet_ml to enable Comet reporting') from exc
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This entry point trains one role on one GPU; launch roles separately")
    if min(args.max_length, args.batch_size, args.grad_accum, args.rank, args.alpha, args.save_steps) <= 0 or args.lr <= 0 or args.epochs <= 0:
        raise ValueError('Lengths, batch sizes, LoRA sizes, LR and epochs must be positive')
    if args.sequence_context_turns and (args.history_dropout or args.keep_ineffective):
        raise ValueError('Sequence experiment cannot combine history dropout or change source filtering')
    if not 0 <= args.dropout < 1 or not 0 <= args.history_dropout <= 1 or args.max_steps == 0 or args.max_steps < -1:
        raise ValueError('Invalid dropout, history_dropout or max_steps')
    args.output = args.output.resolve()
    if args.resume:
        args.resume = args.resume.resolve()
        if not (args.resume / 'trainer_state.json').is_file(): raise ValueError('Resume needs a complete Trainer checkpoint')
        if not (args.output / 'run_config.json').is_file(): raise ValueError('Resume needs the original output directory')
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output is not empty; use a new directory or --resume')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    set_seed(args.seed)
    cuda = torch.cuda.is_available() and args.device != 'cpu'
    if args.device == 'cuda' and not cuda: raise ValueError('CUDA requested but unavailable')
    if not args.dry_run and args.method == 'qlora' and not cuda: raise ValueError('QLoRA requires CUDA; use --method lora --device cpu for smoke tests')
    precision = args.precision
    if precision == 'auto': precision = ('bf16' if torch.cuda.is_bf16_supported() else 'fp16') if cuda else 'fp32'
    if precision == 'bf16' and cuda and not torch.cuda.is_bf16_supported(): raise ValueError('GPU lacks native BF16; use fp16 (V100)')
    if precision == 'fp16' and not cuda: raise ValueError('CPU smoke tests require fp32')
    dtype = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[precision]
    if args.sequence_context_turns:
        if len(args.data)!=1: raise ValueError('Sequence training requires one prepared dataset root')
        from sequence_records import scan_sequences
        entries, audit = scan_sequences(args.data[0], args.role, args.sequence_context_turns)
    else:
        entries, audit = scan_role(args.data, args.role, drop_ineffective=not args.keep_ineffective)
    if args.preserve_selected_order:
        if args.sequence_context_turns or args.max_train != len(entries['train']) or args.max_validation != len(entries['validation']):
            raise ValueError('Preserving order requires a non-sequence dataset and explicit train/validation limits equal to retained rows')
        train, validation = list(entries['train']), list(entries['validation'])
    else:
        train = select_entries(entries['train'], args.max_train, args.seed, args.balance_tasks)
        validation = select_entries(entries['validation'], args.max_validation, args.seed+1)
    if not train or not validation: raise ValueError('Need nonempty train and validation for this role after filtering')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
    args.revision = tokenizer.init_kwargs.get('_commit_hash') or args.revision
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None: raise ValueError('Tokenizer requires pad or eos token')
    tokenizer.padding_side = 'right'
    train_ds = RecordsDataset(train, tokenizer, args.max_length, history_dropout=args.history_dropout, seed=args.seed)
    validation_ds = RecordsDataset(validation, tokenizer, args.max_length)
    # Full selected-subset preflight prevents a late silent truncation/failure during training.
    lengths = []; supervised = 0; history_cleared = 0
    for ds in (train_ds, validation_ds):
        for i in range(len(ds)):
            encoded, cleared = ds.encode_with_info(i); lengths.append(len(encoded['input_ids']))
            if ds is train_ds: history_cleared += int(cleared)
            supervised += sum(t != -100 for t in encoded['labels'])
    selected = {'train': len(train), 'validation': len(validation), 'max_tokens': max(lengths), 'supervised_tokens': supervised,
                'train_history_cleared': history_cleared}
    for name, subset in [('train', train), ('validation', validation)]:
        from collections import Counter
        selected[name+'_by_source_file'] = dict(Counter(e.source for e in subset))
        selected[name+'_by_record_source'] = dict(Counter(read_entry(e)['metadata'].get('source', 'unspecified') for e in subset))
        selected[name+'_by_task'] = dict(Counter(e.task for e in subset))
    config = {k: (str(v) if isinstance(v, Path) else [str(p) for p in v] if k == 'data' else v) for k,v in vars(args).items() if k not in ('resume', 'dry_run')}
    import hashlib
    code_hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (('data/sft_records.py','train/train_sft.py','data/sequence_records.py') if args.sequence_context_turns else ('data/sft_records.py','train/train_sft.py'))}
    contract = {'code_sha256': code_hashes, 'config': config, 'files': audit['files'], 'system_prompt': audit['system_prompt'],
                'chat_template': tokenizer.chat_template, 'selected': selected}
    if args.resume:
        previous = json.loads((args.output / 'run_config.json').read_text())
        if previous != contract: raise ValueError('Resume contract changed (data/model/config/template); use a new run')
    print(json.dumps({'audit': {k:v for k,v in audit.items() if k not in ('files','system_prompt','actions')}, 'selected': selected}, indent=2))
    if args.dry_run: return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'run_config.json').write_text(json.dumps(contract, indent=2)+'\n')
    (args.output/'data_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    versions = {n: importlib.metadata.version(n) for n in ('torch','transformers','peft','accelerate')}
    (args.output/'versions.json').write_text(json.dumps(versions, indent=2)+'\n')
    kwargs = {'revision': args.revision, 'torch_dtype': dtype, 'trust_remote_code': False, 'attn_implementation': 'sdpa'}
    if args.method == 'qlora':
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        import os
        kwargs['device_map'] = {'': int(os.environ.get('LOCAL_RANK', '0'))}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.method == 'qlora': model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, lora)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    training = TrainingArguments(output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, warmup_ratio=.03, lr_scheduler_type='cosine',
        fp16=precision=='fp16', bf16=precision=='bf16', use_cpu=not cuda, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, optim='adamw_torch',
        save_strategy='steps', eval_strategy='steps', save_steps=args.save_steps, eval_steps=args.save_steps,
        save_total_limit=3, logging_steps=10, report_to=[] if args.report_to == 'none' else [args.report_to],
        run_name=f'{args.role.lower()}-{args.output.name}', seed=args.seed, data_seed=args.seed,
        remove_unused_columns=False, label_names=['labels'], dataloader_num_workers=0)
    trainer = Trainer(model=model, args=training, train_dataset=train_ds, eval_dataset=validation_ds,
                      data_collator=AssistantCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.output/'final'))
    tokenizer.save_pretrained(args.output/'final')
    trainer.save_state()
    metrics = trainer.evaluate(); trainer.save_metrics('validation', metrics)
    print(f'Adapter: {args.output / "final"}; select checkpoints using environment SR, not only validation loss.')


if __name__ == '__main__': main()
