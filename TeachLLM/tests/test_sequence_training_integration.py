"""CPU smoke for sequence windows, last-answer loss, adapter save and resume."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'data'),str(ROOT/'tests'),str(ROOT/'eval')]

@unittest.skipUnless(os.environ.get('TEACHLLM_INTEGRATION')=='1','opt-in real training smoke')
class SequenceIntegration(unittest.TestCase):
 def test_train_resume_and_policy_accepts_context(self):
  from transformers import Qwen3Config,Qwen3ForCausalLM,PreTrainedTokenizerFast
  from tokenizers import Tokenizer
  from tokenizers.models import WordLevel
  from tokenizers.pre_tokenizers import Whitespace
  from test_sft_pipeline import record
  from sft_records import scan_role,encode_record
  from build_sequence_sft import build
  from model_policy import ModelPolicy
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);model=root/'model';model.mkdir()
   backend=Tokenizer(WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'system':3,'user':4,'assistant':5,'LEFT':6,'action':7,'<':8,'>':9,'/':10},unk_token='[UNK]'))
   backend.pre_tokenizer=Whitespace()
   tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
   tokenizer.chat_template="{% for message in messages %}{{ message['role'] + '\\n' + message['content'] }}{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}{{ '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant\\n' }}{% endif %}"
   tokenizer.save_pretrained(model)
   Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=8192,tie_word_embeddings=True)).save_pretrained(model)
   data=root/'data'/'crafter';data.mkdir(parents=True)
   for i,split in enumerate(('train','validation','test')):
    rows=[]
    for step in (0,1,2):
     row=record('CRAFTER',tid=i);row['metadata']['step_id']=step;row['metadata']['source']='rl';rows.append(row)
    (data/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
   _,audit=scan_role([data.parent],'CRAFTER')
   cfg={'role':'CRAFTER','keep_ineffective':False,'max_train':0,'max_validation':0,'seed':42,'balance_tasks':True}
   base=root/'base';base.mkdir();(base/'run_config.json').write_text(json.dumps({'config':cfg,'files':audit['files'],'selected':{'train_by_task':{'COLLECT_WOOD':3},'train_by_record_source':{'rl':3}}}))
   seq=root/'seq';build(data.parent,base,seq,'CRAFTER',2)
   rows=[json.loads(line) for line in (seq/'roles/crafter/train.jsonl').read_text().splitlines()]
   r=next(r for r in rows if r['metadata']['step_id']==2)
   encoded=encode_record(tokenizer,r,8192)
   prefix=tokenizer.apply_chat_template(r['messages'][:-1],tokenize=True,add_generation_prompt=True)
   self.assertTrue(all(x==-100 for x in encoded['labels'][:len(prefix)]))
   self.assertTrue(any(x!=-100 for x in encoded['labels'][len(prefix):]))
   output=root/'run'
   cmd=[sys.executable,str(ROOT/'train/train_sft.py'),'--data',str(seq),'--role','CRAFTER','--output',str(output),
        '--model',str(model),'--method','lora','--device','cpu','--max-length','8192','--max-steps','2','--save-steps','1','--grad-accum','1','--sequence-context-turns','2']
   env=dict(os.environ,OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
   for extra in ([],['--resume',str(output/'checkpoint-1')]):
    p=subprocess.run(cmd+extra,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    self.assertEqual(p.returncode,0,p.stderr+'\n'+p.stdout)
   config=json.loads((output/'run_config.json').read_text());self.assertEqual(config['config']['sequence_context_turns'],2)
   policy=ModelPolicy({'CRAFTER':output/'final'},device='cpu',max_length=4096,role_max_lengths={'CRAFTER':8192},max_new_tokens=8)
   view=json.loads(r['messages'][-2]['content']);answer=policy.act('CRAFTER',r['messages'][:-1],view['allowed_actions'])
   self.assertIn(answer['action'],view['allowed_actions'])

if __name__=='__main__':unittest.main()
