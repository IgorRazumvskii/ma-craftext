"""CPU smoke: real Transformers/PEFT update, checkpoint resume and inference loading.
Run explicitly with TEACHLLM_INTEGRATION=1; requires the pinned training dependencies.
No external model download: a tiny random Qwen3 and local tokenizer are constructed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('TEACHLLM_INTEGRATION') == '1', 'opt-in real training smoke')
class TrainingIntegration(unittest.TestCase):
    def test_train_resume_and_reload(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from test_sft_pipeline import record
        sys.path.insert(0,str(ROOT/'eval'))
        from model_policy import ModelPolicy
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); model_dir=tmp/'model'; model_dir.mkdir()
            backend=Tokenizer(WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'system':3,'user':4,'assistant':5,'LEFT':6,'action':7,'<':8,'>':9,'/':10},unk_token='[UNK]'))
            backend.pre_tokenizer=Whitespace()
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
            tokenizer.chat_template="{% for message in messages %}{{ message['role'] + '\\n' + message['content'] }}{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}{{ '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant\\n' }}{% endif %}"
            tokenizer.save_pretrained(model_dir)
            config=Qwen3Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=4096,tie_word_embeddings=True)
            Qwen3ForCausalLM(config).save_pretrained(model_dir)
            data=tmp/'data'/'builder';data.mkdir(parents=True)
            for i,split in enumerate(('train','validation','test')):
                rows=[record(tid=i*100+j) for j in range(2)]
                for j, row in enumerate(rows): row['metadata']['source'] = ('new_mappo', 'heuristic_v4')[j]
                for row in rows:
                    view=json.loads(row['messages'][1]['content']); view['selected_action_history']=['LEFT']
                    row['messages'][1]['content']=json.dumps(view,separators=(',',':'))
                (data/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            output=tmp/'run'
            cmd=[sys.executable,str(ROOT/'train/train_sft.py'),'--data',str(data.parent),'--role','BUILDER','--output',str(output),
                 '--model',str(model_dir),'--method','lora','--device','cpu','--max-length','4096','--max-steps','2','--save-steps','1','--grad-accum','1','--history-dropout','1']
            env=dict(os.environ,OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            self.assertEqual(result.returncode,0,result.stderr+'\n'+result.stdout)
            checkpoint=output/'checkpoint-1'
            self.assertTrue((checkpoint/'optimizer.pt').exists())
            self.assertTrue((output/'final/adapter_model.safetensors').exists())
            run_config=json.loads((output/'run_config.json').read_text())
            self.assertEqual(run_config['selected']['train_by_record_source'], {'new_mappo':1, 'heuristic_v4':1})
            self.assertEqual(run_config['selected']['train_history_cleared'], 2)
            result=subprocess.run(cmd+['--resume',str(checkpoint)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            self.assertEqual(result.returncode,0,result.stderr+'\n'+result.stdout)
            state=json.loads((output/'trainer_state.json').read_text());self.assertEqual(state['global_step'],2)
            policy=ModelPolicy({'BUILDER':output/'final'},device='cpu',max_length=4096,max_new_tokens=8)
            row=record();view=json.loads(row['messages'][1]['content'])
            answer=policy.act('BUILDER',row['messages'][:2],view['allowed_actions'])
            self.assertIn(answer['action'],view['allowed_actions'])
            self.assertIn(answer['error'],[None,'parse_error','role_invalid'])


if __name__=='__main__':unittest.main()
