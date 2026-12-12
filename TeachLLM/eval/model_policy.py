"""One base model, independently trained role adapters, strict action generation."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'data'))
from sft_records import parse_action


class ModelPolicy:
    def __init__(self, adapters, *, device='auto', quantize=False, double_quant=False, max_length=2048, max_new_tokens=32, role_max_lengths=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftConfig, PeftModel
        if not adapters: raise ValueError('Provide at least one role adapter')
        if max_new_tokens < 1 or max_length < 1: raise ValueError('Token limits must be positive')
        self.max_length, self.max_new_tokens = max_length, max_new_tokens
        configs = {role: PeftConfig.from_pretrained(str(path)) for role,path in adapters.items()}
        bases = {c.base_model_name_or_path for c in configs.values()}
        if len(bases) != 1: raise ValueError('Role adapters must use the same base model')
        first = next(iter(adapters))
        self.tokenizer = AutoTokenizer.from_pretrained(str(adapters[first]), trust_remote_code=False)
        self.contracts = {}; self.role_max_lengths = {}
        role_max_lengths = role_max_lengths or {}
        for role, path in adapters.items():
            path = Path(path)
            run_path = path.parent/'run_config.json'
            if not run_path.is_file(): raise ValueError(f'Missing training contract next to {path}')
            contract = json.loads(run_path.read_text())
            if contract['config']['role'] != role: raise ValueError(f'Adapter {path} was not trained for {role}')
            if contract['chat_template'] != self.tokenizer.chat_template: raise ValueError('Role chat templates differ')
            role_limit = role_max_lengths.get(role, max_length)
            if role_limit < 1 or contract['config']['max_length'] < role_limit:
                raise ValueError('Inference max_length exceeds training contract')
            self.role_max_lengths[role] = role_limit
            self.contracts[role] = contract
        systems = {c['system_prompt'] for c in self.contracts.values()}
        revisions = {c['config']['revision'] for c in self.contracts.values()}
        if len(systems) != 1 or len(revisions) != 1: raise ValueError('Role prompt/revision contracts differ')
        cuda = torch.cuda.is_available() and device != 'cpu'
        if device == 'cuda' and not cuda: raise ValueError('CUDA requested but unavailable')
        if quantize and not cuda: raise ValueError('4-bit inference requires CUDA')
        if double_quant and not quantize: raise ValueError('Double quantization requires 4-bit inference')
        self.device = 'cuda:0' if cuda else 'cpu'
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        kwargs = {'torch_dtype': dtype, 'attn_implementation': 'sdpa', 'revision': revisions.pop(), 'trust_remote_code': False}
        if quantize:
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=double_quant, bnb_4bit_compute_dtype=dtype)
            kwargs['device_map'] = {'': 0}
        model = AutoModelForCausalLM.from_pretrained(bases.pop(), **kwargs)
        self.model = PeftModel.from_pretrained(model, str(adapters[first]), adapter_name=first)
        for role,path in adapters.items():
            if role != first: self.model.load_adapter(str(path), adapter_name=role)
        if not quantize: self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = True
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token = self.tokenizer.eos_token

    def act(self, role, messages, allowed):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        if messages[0]['content'] != self.contracts[role]['system_prompt']:
            raise ValueError('Inference system prompt differs from training')
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(ids)+self.max_new_tokens > self.role_max_lengths[role]:
            raise ValueError('Inference context budget exceeded; do not silently truncate observation')
        inputs = torch.tensor([ids], device=self.device)
        stop_ids = self.tokenizer.encode('</action>', add_special_tokens=False)
        class StopAction(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return bool(stop_ids) and input_ids[0, -len(stop_ids):].tolist() == stop_ids
        self.model.set_adapter(role)
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([StopAction()]))
        # Generation starts at padded input WIDTH, never attention_mask.sum().
        raw = self.tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True)
        label = parse_action(raw)
        error = 'parse_error' if label is None else 'role_invalid' if label not in allowed else None
        return {'raw': raw, 'action': label if error is None else 'NOOP', 'error': error}
