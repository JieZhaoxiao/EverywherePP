from .registry import ASSETS, read, resolve


class ClipClassifier:
    def __init__(self,name,device,weights=None):
        import torch
        self.name,self.device=name,device
        meta=resolve(name, weights)
        if meta.get('status')!='READY':raise FileNotFoundError(name)
        self.meta=meta
        classes=read(ASSETS/'class_aliases.json')['classes']
        prompts=[meta['prompt'].format(**{'class':x['name']}) for x in classes]
        if name=='siglip':
            from transformers import AutoProcessor,AutoModel
            self.processor=AutoProcessor.from_pretrained(meta['path'],local_files_only=True)
            self.model=AutoModel.from_pretrained(meta['path'],local_files_only=True).to(device).eval()
            tokens=self.processor.tokenizer(prompts,padding='max_length',max_length=64,truncation=True,return_tensors='pt').to(device)
            with torch.inference_mode():
                self.text=self.model.get_text_features(**tokens)
                if not torch.is_tensor(self.text):self.text=self.text.pooler_output
                self.text=torch.nn.functional.normalize(self.text,dim=-1)
        else:
            import open_clip
            arch={'clip_rn50':'RN50','clip_vit_b32':'ViT-B-32','openclip_h14':'ViT-H-14'}[name]
            self.model,_,self.preprocess=open_clip.create_model_and_transforms(arch,pretrained=meta['path'],device=device,
                force_quick_gelu=name in ['clip_rn50','clip_vit_b32'])
            self.model.eval()
            tokenizer=open_clip.get_tokenizer(arch)
            with torch.inference_mode():
                self.text=torch.cat([self.model.encode_text(tokenizer(prompts[i:i+64]).to(device)).float() for i in range(0,1000,64)])
                self.text=torch.nn.functional.normalize(self.text,dim=-1)
    def predict(self,images):
        import torch
        with torch.inference_mode():
            if self.name=='siglip':
                inputs=self.processor(images=images,return_tensors='pt').to(self.device)
                feats=self.model.get_image_features(**inputs)
                if not torch.is_tensor(feats):feats=feats.pooler_output
            else:
                x=torch.stack([self.preprocess(im) for im in images]).to(self.device)
                feats=self.model.encode_image(x).float()
            feats=torch.nn.functional.normalize(feats,dim=-1)
            return (feats@self.text.T).argmax(1).cpu().tolist()
