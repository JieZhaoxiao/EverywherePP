from .registry import resolve

CAPTION_PROMPT = 'Please describe this image in one concise sentence.'


class Captioner:
    def __init__(self,name,device='cuda:0',weights=None):
        import torch
        import transformers as tr
        meta=resolve(name, weights)
        self.name,self.device=name,device
        self.processor=tr.AutoProcessor.from_pretrained(meta['path'],local_files_only=True)
        cls={
            'blip2_flan_t5_xl':'Blip2ForConditionalGeneration',
            'instructblip_vicuna_13b':'InstructBlipForConditionalGeneration',
            'llava_1_5_7b':'LlavaForConditionalGeneration',
            'internvl3_8b':'InternVLForConditionalGeneration',
            'qwen3_5_9b':'Qwen3_5ForConditionalGeneration',
        }[name]
        self.model,loading=getattr(tr,cls).from_pretrained(meta['path'],local_files_only=True,
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='eager',output_loading_info=True)
        if loading.get('missing_keys') or loading.get('unexpected_keys') or loading.get('mismatched_keys'):
            raise ValueError('Checkpoint does not match architecture: '+str(loading))
        self.model=self.model.to(device).eval()
        self.is_encoder_decoder=self.model.config.is_encoder_decoder
        if not self.is_encoder_decoder and hasattr(self.processor,'tokenizer'):
            self.processor.tokenizer.padding_side='left'
    def caption(self,images):
        import torch
        n=len(images)
        if self.name in ['blip2_flan_t5_xl','instructblip_vicuna_13b']:
            inputs=self.processor(images=images,text=[CAPTION_PROMPT]*n,padding=True,return_tensors='pt')
        else:
            if self.name=='llava_1_5_7b':
                texts=['USER: <image>\n'+CAPTION_PROMPT+' ASSISTANT:']*n
            else:
                messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':CAPTION_PROMPT}]}]
                texts=[self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**({'enable_thinking':False} if self.name=='qwen3_5_9b' else {}))]*n
            inputs=self.processor(images=images,text=texts,padding=True,return_tensors='pt')
        inputs={k:v.to(self.device,dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else (v.to(self.device) if torch.is_tensor(v) else v) for k,v in inputs.items()}
        with torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=64,do_sample=False,num_beams=1,use_cache=True)
        # BLIP2 adds visual tokens internally, and its decoder-only output contains
        # generated tokens only. InstructBLIP likewise returns generated tokens.
        if self.name not in ['blip2_flan_t5_xl','instructblip_vicuna_13b'] and not self.is_encoder_decoder:
            generated=generated[:,inputs['input_ids'].shape[1]:]
        return self.processor.batch_decode(generated,skip_special_tokens=True)
